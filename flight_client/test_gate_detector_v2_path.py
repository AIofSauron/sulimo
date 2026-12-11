"""DET_CORNERS_V2: the corner-centric path wired into the flight detector.

Two things are being tested, and only two:

  1. THE MAPPING IS RIGHT. `gate_corners_v2` works in the OpenCV camera frame
     (right, down, forward); `gate_detector` works in (forward, right, down)
     and then rotates by the mount tilt and adds the lever arm. A frame is
     RENDERED here through a known pose with the drone's own K and distortion
     (the renderer is `test_gate_corners_v2`'s, imported rather than copied, so
     there is exactly one renderer in the repo), so the body-frame forward
     component the detector emits is checkable against the metres the gate was
     drawn at -- which is the whole content of "the same conventions regime 1
     uses".

  2. NOTHING ELSE MOVED. With the flag off, `observe_all` must be what it was.
     The reference is not a stored string: it is the v1 cascade run directly
     (`_observe_impl` per detection, largest-first), which is literally what
     `observe_all` did before the dispatch line was added.

The verdict module is monkeypatched through `sys.modules`, since
`gate_detector._v2_judge` imports it lazily by name -- that is also the test
that a 'reject' is NOT dropped: the observation still comes back, it is only
unpublished.
"""

import os
import sys

import subprocess                                     # noqa: E402

import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:       # was os.environ.setdefault: AIGP_DRONE is a parameter now
    params.override({"AIGP_DRONE": "gollum"}, "test: test_gate_detector_v2_path")   # gollum: the one calibration in this repository

import numpy as np                                    # noqa: E402
import pytest                                         # noqa: E402

import params  # noqa: E402
import gate_detector as gd                            # noqa: E402
from test_gate_corners_v2 import pose, render         # noqa: E402

pytest.importorskip("gate_segment_v2")

# gate_detector reads DET_CORNERS_V2 ONCE at import and is a SINGLETON in a
# pytest session -- another test module may already have imported it with the
# env unset, and a reload here would rebind its classes under everyone else.
# So the env->flag wiring is tested in a subprocess (below) and the tests here
# flip the module attribute, which is the same switch every code path reads.
# The session is left at the shipping default.
gd.DET_CORNERS_V2 = False

Z_M = 8.0                       # metres along the optical axis the gate is drawn at
POS_TOL = 0.02                  # 2 % on the body-frame forward component


@pytest.fixture(scope="module")
def frame():
    R, t = pose(Z=Z_M)
    return render(R, t)


class _V(object):
    def __init__(self, label, score):
        self.label, self.score, self.reasons = label, score, []


class _FakeVerdict(object):
    """A stand-in `gate_verdict_v2` module."""

    def __init__(self, label, score=0.0):
        self.label, self.score = label, score

    def judge_all(self, gcs, img_bgr=None, K=None, cfg=None):
        return [_V(self.label, self.score) for _ in gcs]


def _on(monkeypatch):
    monkeypatch.setattr(gd, "DET_CORNERS_V2", True)
    return gd.GateDetector()


def _off(monkeypatch):
    monkeypatch.setattr(gd, "DET_CORNERS_V2", False)
    return gd.GateDetector()


# =========================================================================
# 0. the flag itself
# =========================================================================

@pytest.mark.parametrize("env,want", [(None, "False"), ("0", "False"), ("1", "True")])
def test_env_flag_reaches_the_detector(env, want):
    """DET_CORNERS_V2 is read from the parameters at import (the environment until
    2026-09-21), and its DEFAULT is OFF -- the flight behaviour must not move until the
    corner recall of this path has been measured (tools/replay/corner_recall.py)."""
    code =("import sys; sys.path.insert(0, %r)\n" % os.path.dirname(os.path.abspath(__file__))
            + "import params\n"
            + ("" if env is None else "params.override({'DET_CORNERS_V2': %r}, 'test')\n" % env)
            + "import gate_detector as gd; print(gd.DET_CORNERS_V2)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == want, out.stdout + out.stderr


# =========================================================================
# 1. the flag ON: eight corners, a body-frame position, published
# =========================================================================

def test_v2_path_emits_eight_corners_in_body_frame(monkeypatch, frame):
    det = _on(monkeypatch)
    # The MAPPING on one rendered frame, so the acceptance filter is off: it is on by default and refuses
    # a pose seen once ('persistence hits=1', range_trusted False, the normal dropped -- what failed here
    # since that default, and is the filter doing its job). Its own tests: test_the_localize_filter_*.
    monkeypatch.setattr(gd, "DET_V2_LOCALIZE_FILTER", False)
    obs = det.observe_all(det.detect(frame), img_bgr=frame)
    assert len(obs) == 1, "one gate was rendered, %d came back" % len(obs)
    o = obs[0]

    assert o.uv8 is not None and o.uv8.shape == (8, 2)
    assert o.vis8 is not None and o.vis8.shape == (8,)
    assert o.n_corners == 8, (o.n_corners, o.vis8)
    assert np.isfinite(o.uv8).all()
    # all eight present -> the OUTER square is complete, so corners_px is it
    assert o.corners_px is not None and np.asarray(o.corners_px).shape == (4, 2)
    assert np.allclose(np.asarray(o.corners_px, float), o.uv8[4:8].astype(float))
    assert o.method.startswith("v2+pnp+trusted") and o.method.endswith("+outer"), o.method

    # THE MAPPING. pos_body is (fwd, right, down) after the tilt rotation and
    # the camera lever arm; the gate was drawn Z_M m down the optical axis.
    p = np.asarray(o.pos_body_xyz, float)
    assert abs(p[0] - Z_M) / Z_M < POS_TOL, p
    assert abs(o.range_m - Z_M) / Z_M < POS_TOL, o.range_m
    # a fronto-parallel gate: the normal is the body forward axis, and in
    # particular its DOWN component is small (the horizontality guard's input)
    n = np.asarray(o.normal_body_xyz, float)
    assert abs(abs(n[0]) - 1.0) < 0.05 and abs(n[2]) <= gd._MAX_GATE_NORMAL_TILT_Z, n

    assert o.pose_trusted is True
    assert o.range_trusted is True and o.reliable is True
    # gate_verdict_v2 is optional and is imported lazily: whichever way it
    # resolves, a clean fronto gate must not come back rejected.
    assert o.verdict in ("gate", "uncertain"), (o.verdict, o.verdict_score)
    assert np.isnan(o.verdict_score) or 0.0 <= o.verdict_score <= 1.0, o.verdict_score
    assert o.reproj_max_px is not None and o.reproj_max_px < 2.0
    assert o.merged_junk is False and o.split_from is None
    assert gd._observation_verified(o) is True


def test_v2_detect_stubs_match_the_observations(monkeypatch, frame):
    """`dets = det.detect(img); obs = det.observe_all(dets, img)` still works,
    and the stubs describe the same candidates (vision_rx.py:1940)."""
    det = _on(monkeypatch)
    dets = det.detect(frame)
    assert len(dets) == 1 and dets[0].label in gd.GATE_PROMPTS
    obs = det.observe_all(dets, img_bgr=frame)
    assert tuple(obs[0].bbox_used) == tuple(dets[0].bbox_xyxy)
    assert obs[0].area_px == pytest.approx(float(dets[0].area))


def test_v2_stats_are_recorded(monkeypatch, frame):
    det = _on(monkeypatch)
    before = gd.VIS_OBSERVE_STATS["v2_ms"]
    det.detect_and_observe_v2(frame)
    assert gd.VIS_OBSERVE_STATS["v2_ms"] > before


# =========================================================================
# 2. a 'reject' verdict: unpublished, still returned
# =========================================================================

def test_rejected_verdict_is_unpublished_but_returned(monkeypatch, frame):
    det = _on(monkeypatch)
    monkeypatch.setitem(sys.modules, "gate_verdict_v2", _FakeVerdict("reject", -3.5))
    obs = det.detect_and_observe_v2(frame)
    assert len(obs) == 1, "a rejected gate must still be RETURNED"
    o = obs[0]
    assert o.verdict == "reject" and o.verdict_score == pytest.approx(-3.5)
    assert o.n_corners == 8 and o.pose_trusted is True   # the corners survive the verdict
    assert gd._observation_verified(o) is False, "a reject must not be published"


def test_no_verdict_module_means_every_detection_is_a_gate(monkeypatch, frame):
    """gate_verdict_v2 is imported LAZILY and may not be installed: with no
    judge the corner path publishes on its own evidence."""
    det = _on(monkeypatch)
    monkeypatch.setitem(sys.modules, "gate_verdict_v2", None)   # -> ImportError
    o = det.detect_and_observe_v2(frame)[0]
    assert o.verdict == "gate" and np.isnan(o.verdict_score)
    assert gd._observation_verified(o) is True


def test_uncertain_verdict_is_published(monkeypatch, frame):
    det = _on(monkeypatch)
    monkeypatch.setitem(sys.modules, "gate_verdict_v2", _FakeVerdict("uncertain", 0.4))
    o = det.detect_and_observe_v2(frame)[0]
    assert o.verdict == "uncertain"
    assert gd._observation_verified(o) is True


def test_pose_less_two_corner_observation_is_published(monkeypatch, frame):
    """Corners are the product: no pose, two corners, still published."""
    det = _on(monkeypatch)
    o = det.detect_and_observe_v2(frame)[0]
    o.pose_trusted = False
    o.n_corners = 2
    assert gd._observation_verified(o) is True
    o.n_corners = 1
    assert gd._observation_verified(o) is False


# =========================================================================
# 2b. DET_V2_FAR_BEARING: far gates as bearing-only sightings
#
#     Two halves of one flag, and only one of them needs the C++:
#
#       * the PYTHON half (here, no native module required): a gate whose pose
#         solved PAST the localize window (LOC_MAX_RANGE_M) is published with
#         `range_trusted` cleared instead of trusted to the end of the detector's
#         own cap. Its corners and pose are untouched.
#
#     The window is 20 m again (it was RELIABLE_RANGE_M, 80 m, for part of
#     2026-09-20; FAR_PUBLISH_MAX_RANGE_M reversed that on the flight path). These
#     two tests set it explicitly anyway: what they are about is the RULE, not the
#     number, and a 90 m render would be 20 px of gate and would be testing the
#     corner extractor instead.
#       * the C++ half: a candidate the speed prune never extracted comes back
#         as a corner-less emit with a centre. That one is exercised in
#         test_gate_v2_far_bearing.py, which the native module gates.
# =========================================================================

FAR_Z_M = 22.0                  # past the window these two tests set, inside the 25 m prune
FAR_WINDOW_M = 20.0             # what _V2_FAR_BEARING_WINDOW_M is set to here


@pytest.fixture(scope="module")
def far_frame():
    R, t = pose(Z=FAR_Z_M)
    return render(R, t)


def test_far_pose_is_range_trusted_with_the_flag_off(monkeypatch, far_frame):
    """The behaviour being changed: a fit past the window is trusted anyway, because the
    detector's own cap is RELIABLE_RANGE_M and it has never known about the window."""
    det = _on(monkeypatch)
    monkeypatch.setattr(gd, "_V2_FAR_BEARING_WINDOW_M", FAR_WINDOW_M)
    monkeypatch.setattr(gd, "DET_V2_FAR_BEARING", False)
    monkeypatch.setitem(sys.modules, "gate_verdict_v2", _FakeVerdict("gate", 0.9))
    o = det.detect_and_observe_v2(far_frame)[0]
    assert o.pose_trusted, o.method
    assert o.range_m > gd._V2_FAR_BEARING_WINDOW_M, o.range_m
    assert o.range_trusted is True


def test_far_pose_is_published_bearing_only_with_the_flag_on(monkeypatch, far_frame):
    """With the flag on the same fit is still PUBLISHED -- the bearing is the point -- but
    its range is no longer trusted, which is what map_fusion reads to fuse the ray with an
    uninformative radial noise instead of a metric position."""
    det = _on(monkeypatch)
    monkeypatch.setattr(gd, "_V2_FAR_BEARING_WINDOW_M", FAR_WINDOW_M)
    monkeypatch.setattr(gd, "DET_V2_FAR_BEARING", True)
    monkeypatch.setitem(sys.modules, "gate_verdict_v2", _FakeVerdict("gate", 0.9))
    o = det.detect_and_observe_v2(far_frame)[0]
    assert o.range_m > gd._V2_FAR_BEARING_WINDOW_M, o.range_m
    assert o.range_trusted is False and o.reliable is False
    assert o.pose_trusted is True, "the POSE is still good; only its range is not used"
    assert o.n_corners >= 2 and o.bearing_az_rad is not None
    assert gd._observation_verified(o) is True, "a far gate must still be published"


def test_a_near_gate_is_untouched_by_the_flag(monkeypatch, frame):
    """The flag may not cost anything inside the window: the 8 m gate of the rest of this
    module is trusted with the flag either way."""
    det = _on(monkeypatch)
    monkeypatch.setitem(sys.modules, "gate_verdict_v2", _FakeVerdict("gate", 0.9))
    monkeypatch.setattr(gd, "DET_V2_FAR_BEARING", False)
    off = det.detect_and_observe_v2(frame)[0]
    det._v2_frame = None
    monkeypatch.setattr(gd, "DET_V2_FAR_BEARING", True)
    on = det.detect_and_observe_v2(frame)[0]
    assert off.range_trusted is True and on.range_trusted is True
    assert off.method == on.method
    assert on.far_bearing is False


def test_a_far_bearing_emit_is_published_although_the_verdict_found_no_evidence(
        monkeypatch, frame):
    """`_observation_verified`'s carve-out, on a hand-built observation so it is tested as
    the RULE it is rather than through whatever a renderer happens to produce.

    A corner-less far emit reaches the verdict with nothing to weigh -- no pose, no
    reprojection, no ring/hole colour -- so it lands in 'no_evidence'. That is an absence
    this path chose, not a judgement, and it publishes. Every other reject is a positive
    complaint about the blob and does not."""
    det = _on(monkeypatch)
    monkeypatch.setitem(sys.modules, "gate_verdict_v2", _FakeVerdict("gate", 0.9))
    o = det.detect_and_observe_v2(frame)[0]
    o.far_bearing = True
    o.n_corners = 0
    o.pose_trusted = False

    o.verdict, o.verdict_reason = "gate", "opening_ok"
    assert gd._observation_verified(o) is True
    o.verdict, o.verdict_reason = "uncertain", "weak_evidence"
    assert gd._observation_verified(o) is True
    o.verdict, o.verdict_reason = "reject", "no_evidence"
    assert gd._observation_verified(o) is True, "the evidence was withheld, not weighed"
    o.verdict, o.verdict_reason = "reject", "no_hole"
    assert gd._observation_verified(o) is False, "a positive complaint must still veto"
    o.verdict, o.verdict_reason = "reject", "sliver"
    assert gd._observation_verified(o) is False
    # and the ordinary rule is unchanged for everything else
    o.far_bearing = False
    o.verdict, o.verdict_reason = "reject", "no_evidence"
    assert gd._observation_verified(o) is False


def test_the_verdict_s_first_reason_reaches_the_observation(monkeypatch, frame):
    """`_v2_judge` carries it, `_v2_observation` stores it. Without that, the carve-out
    above has nothing to test."""
    det = _on(monkeypatch)

    class _WithReasons(_FakeVerdict):
        def judge_all(self, gcs, img_bgr=None, K=None, cfg=None):
            out = []
            for _ in gcs:
                v = _V("reject", -1.0)
                v.reasons = ["no_evidence", "and_more"]
                out.append(v)
            return out

    monkeypatch.setitem(sys.modules, "gate_verdict_v2", _WithReasons("reject"))
    o = det.detect_and_observe_v2(frame)[0]
    assert o.verdict == "reject" and o.verdict_reason == "no_evidence"


# =========================================================================
# 3. the flag OFF: the classical path, unchanged
# =========================================================================

def test_flag_off_is_the_v1_cascade(monkeypatch, frame):
    """observe_all with the flag off == the v1 cascade run by hand, which is
    exactly what observe_all was before the dispatch line."""
    det = _off(monkeypatch)
    dets = det.detect(frame)
    got = det.observe_all(dets, img_bgr=frame)

    gate_dets = [d for d in dets if d.label in gd.GATE_PROMPTS]
    gate_dets.sort(key=lambda d: d.area if d.area is not None else 0.0, reverse=True)
    want = [det._observe_impl(d, img_bgr=frame) for d in gate_dets]
    want = [o for o in want if o is not None and o.range_m <= det.max_range_m]

    assert [o.method for o in got] == [o.method for o in want]
    for a, b in zip(got, want):
        assert np.allclose(np.asarray(a.pos_body_xyz, float),
                           np.asarray(b.pos_body_xyz, float))
    # none of the v2 fields are touched by the classical path
    assert all(o.uv8 is None and o.vis8 is None and o.n_corners is None
               and o.verdict is None for o in got)
    assert all(not o.method.startswith("v2+") for o in got)
    assert any("solvepnp" in o.method for o in got), [o.method for o in got]


# =========================================================================
# 4. SPEED.md row 15: one strong mask shared per frame between the classical
#    and v2 detectors (_shared_strong / _strong_frame / _strong_mask)
# =========================================================================

def test_detect_hsv_reuses_a_memoised_strong_mask(frame):
    """A `_strong_mask` memoised on the SAME frame object (as `_v2_detect` leaves behind
    after a native call) makes `_detect_hsv` skip recomputing `_red_gate_mask` -- but the
    detections it returns must be byte-identical to a fresh detector computing it itself."""
    det = gd.GateDetector()
    det._strong_frame, det._strong_mask = frame, gd._red_gate_mask(frame)
    got = det._detect_hsv(frame)
    want = gd.GateDetector()._detect_hsv(frame)
    assert len(got) == len(want) and len(got) >= 1
    for a, b in zip(got, want):
        assert a.bbox_xyxy == b.bbox_xyxy
        assert a.area == b.area
        assert a.clipped == b.clipped
        assert a.opening_ok == b.opening_ok
        assert np.array_equal(a.contour, b.contour)
        assert (a.holes is None) == (b.holes is None)
        for ha, hb in zip(a.holes or [], b.holes or []):
            assert np.array_equal(ha, hb)
        assert np.array_equal(a.mask, b.mask)


def test_detect_hsv_different_frame_object_does_not_reuse_the_memo(frame):
    """A memo keyed on a DIFFERENT frame object -- even one with identical pixels -- must
    not be used: `_shared_strong` is an identity check (like `_v2_frame`), not a value one."""
    det = gd.GateDetector()
    other = frame.copy()
    det._strong_frame, det._strong_mask = other, gd._red_gate_mask(other)
    assert det._shared_strong(frame) is None
    got = det._detect_hsv(frame)
    want = gd.GateDetector()._detect_hsv(frame)
    assert [d.bbox_xyxy for d in got] == [d.bbox_xyxy for d in want]
    # _detect_hsv computed and memoised its OWN mask for `frame`, not `other`'s
    assert det._strong_frame is frame


class _FakeV2Native(object):
    """A stand-in `gate_corners_v2.detect_gates_v2` claiming to be gate_v2_native's (its
    `__module__`), so `_v2_detect` treats it as native and offers it the shared mask."""
    __module__ = "gate_v2_native"

    def __init__(self):
        self.calls = []

    def __call__(self, img_bgr, K=None, dist=None, seg_cfg=None, cfg=None, debug=None,
                strong_mask=None):
        self.calls.append(strong_mask)
        return []


def test_v2_detect_passes_strong_mask_only_when_the_frame_matches(monkeypatch, frame):
    import gate_corners_v2 as gc2
    fake = _FakeV2Native()
    monkeypatch.setattr(gc2, "detect_gates_v2", fake)
    det = gd.GateDetector()

    # no memo yet: the native call gets no strong_mask
    det._v2_detect(frame)
    assert fake.calls[-1] is None

    # a same-frame memo IS offered to the native call
    mask = gd._red_gate_mask(frame)
    det._strong_frame, det._strong_mask = frame, mask
    det._v2_frame = None            # force a re-detect; the gcs memo would short-circuit else
    det._v2_detect(frame)
    assert fake.calls[-1] is mask

    # a DIFFERENT frame object: the memo must not be reused
    other = frame.copy()
    det._v2_frame = None
    det._v2_detect(other)
    assert fake.calls[-1] is None


def test_v2_detect_picks_up_last_strong_mask_when_native(monkeypatch, frame):
    """After a native call, `_v2_detect` asks `gate_v2_native.last_strong_mask(img_bgr)` and
    memoises what it returns -- the contract `_detect_hsv` (or a later `_v2_detect`) reuses."""
    import gate_corners_v2 as gc2
    import gate_v2_native
    fake = _FakeV2Native()
    monkeypatch.setattr(gc2, "detect_gates_v2", fake)
    produced = gd._red_gate_mask(frame)
    monkeypatch.setattr(gate_v2_native, "last_strong_mask", lambda img: produced, raising=False)
    det = gd.GateDetector()
    det._v2_detect(frame)
    assert det._strong_frame is frame
    assert det._strong_mask is produced


def test_v2_detect_python_path_never_offered_strong_mask(monkeypatch, frame):
    """The frozen Python `detect_gates_v2` has no `strong_mask` kwarg: it must be called
    exactly as before, with no such argument, even when a same-frame memo exists (a
    TypeError here would mean the kwarg leaked into the non-native call)."""
    import gate_corners_v2 as gc2
    calls = []

    def fake_python(img_bgr, K=None, dist=None, seg_cfg=None, cfg=None, debug=None):
        calls.append(1)
        return []
    fake_python.__module__ = "gate_corners_v2"
    monkeypatch.setattr(gc2, "detect_gates_v2", fake_python)
    det = gd.GateDetector()
    det._strong_frame, det._strong_mask = frame, gd._red_gate_mask(frame)
    det._v2_detect(frame)
    assert calls == [1]


# =========================================================================
# 5. THE MAP PATH REACHES v2 WITH THE NATIVE DETECTOR
#
# A --gate-map (course) run's every-blob path is observe_all, and the v2
# dispatch is the one line at the top of it. The native detector used to
# override observe_all wholesale with the C++ classical cascade, so that line
# was never executed and --gate-map + a v2 mode + --native detector/both was
# refused at parse time. The fix is that the native class overrides
# _observe_all_classical -- the v1 cascade only -- and inherits observe_all.
#
# These two tests are that fix, and nothing more: the v2 path itself is
# tested above and on the board, not here.
# =========================================================================

def test_the_extraction_did_not_change_the_classical_path(monkeypatch, frame):
    """observe_all with the flag off IS _observe_all_classical -- the split is
    transparent, which is what lets the native class override just the half."""
    det = _off(monkeypatch)
    dets = det.detect(frame)
    got = det.observe_all(dets, img_bgr=frame)
    want = det._observe_all_classical(dets, img_bgr=frame)
    assert [o.method for o in got] == [o.method for o in want]
    for a, b in zip(got, want):
        assert np.allclose(np.asarray(a.pos_body_xyz, float),
                           np.asarray(b.pos_body_xyz, float))


def _mode(monkeypatch, mode):
    """A detector under one --gate-detector mode, wired as start_sequence wires it."""
    params.override({"GATE_DETECTOR_MODE": mode}, "test")
    monkeypatch.setattr(gd, "DET_CORNERS_V2", mode != "classical")
    return gd.GateDetector()


@pytest.mark.parametrize("env,flag,want", [
    (None, False, "classical"), (None, True, "hybrid-v2-first"),
    ("", True, "hybrid-v2-first"), ("nonsense", True, "hybrid-v2-first"),
    ("classical", True, "classical"), ("v2", True, "v2"),
    ("hybrid-v2-first", True, "hybrid-v2-first"), ("hybrid-v1-first", True, "hybrid-v1-first"),
    ("V1pV2", True, "V1pV2"), ("hybrid-merge", True, "V1pV2"),
])
def test_detector_mode_resolver(monkeypatch, env, flag, want):
    params.override({"GATE_DETECTOR_MODE": env}, "test")     # None = not named
    monkeypatch.setattr(gd, "DET_CORNERS_V2", flag)
    assert gd.detector_mode() == want


def test_the_old_mode_names_still_resolve():
    """`hybrid-merge` was V1pV2's name until 2026-09-20. Commands, run configs and
    reports written with it have to go on meaning the same mode -- and it must resolve
    to the CANONICAL name, so nothing downstream sees two spellings of one mode."""
    assert "V1pV2" in gd.GATE_DETECTOR_MODES
    assert "hybrid-merge" not in gd.GATE_DETECTOR_MODES     # an alias, not a mode
    assert gd.resolve_mode("hybrid-merge") == "V1pV2"
    assert gd.resolve_mode("V1pV2") == "V1pV2"
    assert gd.resolve_mode("nonsense") is None
    assert gd.resolve_mode("") is None
    assert gd.resolve_mode(None) is None
    for m in gd.GATE_DETECTOR_MODES:
        assert gd.resolve_mode(m) == m
    assert set(gd.GATE_DETECTOR_MODE_CHOICES) == set(gd.GATE_DETECTOR_MODES) | {"hybrid-merge"}


def test_gate_hold_restates_the_alias_map_without_drift():
    """gate_hold imports gate_detector lazily and so restates both the mode tuple and
    the alias map. This is what stops the box and the course disagreeing."""
    gh = pytest.importorskip("gate_hold")
    assert tuple(gh.GATE_DETECTOR_MODES) == tuple(gd.GATE_DETECTOR_MODES)
    assert gh.GATE_DETECTOR_MODE_ALIASES == gd.GATE_DETECTOR_MODE_ALIASES
    for name in list(gd.GATE_DETECTOR_MODES) + list(gd.GATE_DETECTOR_MODE_ALIASES)             + ["", "nonsense", "V2", "hybrid"]:
        assert gh.resolve_mode(name) == gd.resolve_mode(name), name
    # an alias given to the constructor reads back as the canonical name
    assert gh.GateMeasurement(5.0, mode="hybrid-merge").mode() == "V1pV2"


def _obs_at(bbox, area, method="hsv+solvepnp"):
    """A minimal GateObservation at a given bbox -- enough for the merge rule, which
    reads bbox_used and area_px and nothing else."""
    return gd.GateObservation(
        range_m=8.0, bearing_az_rad=0.0, bearing_el_rad=0.0,
        pos_body_xyz=np.array([8.0, 0.0, 0.0]), bbox_used=tuple(float(v) for v in bbox),
        method=method, area_px=float(area), range_trusted=True)


@pytest.mark.parametrize("env,flag", [
    (None, False), (None, True), ("", True), ("nonsense", True), ("classical", True),
    ("v2", True), ("hybrid-v2-first", True), ("hybrid-v1-first", True), ("v2", False),
    ("V1pV2", True), ("hybrid-merge", True),
])
def test_the_course_resolves_the_mode_exactly_as_the_box_does(monkeypatch, env, flag):
    """gate_hold restates the rule instead of importing it (its tests stub this
    module out), so this is what stops the box and the course disagreeing about what
    a --gate-detector value means."""
    gh = pytest.importorskip("gate_hold")
    params.override({"GATE_DETECTOR_MODE": env}, "test")     # None = not named
    monkeypatch.setattr(gd, "DET_CORNERS_V2", flag)
    m = gh.GateMeasurement(5.0)
    monkeypatch.setattr(m, "_detector", lambda: (gd, None))
    assert m.mode() == gd.detector_mode(), (env, flag, m.mode(), gd.detector_mode())


def test_mode_tuples_match_gate_hold():
    gh = pytest.importorskip("gate_hold")
    assert gh.GATE_DETECTOR_MODES == gd.GATE_DETECTOR_MODES


def test_v2_mode_is_v2_alone_on_the_map_path(monkeypatch, frame):
    """mode v2: no classical stage, ever -- as on the box."""
    det = _mode(monkeypatch, "v2")
    monkeypatch.setattr(det, "_observe_all_classical",
                        lambda *a, **k: pytest.fail("mode v2 must not run the classical stage"))
    obs = det.observe_all(det.detect(frame), img_bgr=frame)
    assert obs and all(o.method.startswith("v2+") for o in obs), [o.method for o in obs]


def test_hybrid_v2_first_keeps_v2_when_v2_accepts(monkeypatch, frame):
    """A clean gate: v2's pose is trusted, so the classical stage does not run."""
    det = _mode(monkeypatch, "hybrid-v2-first")
    monkeypatch.setattr(det, "_observe_all_classical",
                        lambda *a, **k: pytest.fail("v2 accepted; the classical stage must not run"))
    obs = det.observe_all(det.detect(frame), img_bgr=frame)
    assert obs and all(o.method.startswith("v2+") for o in obs)
    assert gd._v2_accepted(obs) is True


def test_hybrid_v2_first_falls_through_when_v2_has_no_trusted_pose(monkeypatch, frame):
    """The box's rule: v2 judged 'reject' (or no trusted pose) -> the classical fits
    run on the SAME frame and are what the frame yields."""
    det = _mode(monkeypatch, "hybrid-v2-first")
    monkeypatch.setitem(sys.modules, "gate_verdict_v2", _FakeVerdict("reject"))
    calls = []
    monkeypatch.setattr(det, "_observe_all_classical",
                        lambda dets, img_bgr=None: calls.append(1) or ["v1-obs"])
    assert det.observe_all(det.detect(frame), img_bgr=frame) == ["v1-obs"]
    assert calls == [1], "the classical stage must run on the same frame"


def test_hybrid_v2_first_goes_silent_when_neither_stage_finds_anything(monkeypatch, frame):
    """...and if the classical stage finds nothing either and every v2 candidate is a
    reject, the frame is silent: rejects are withheld by the publish gate, as they are
    on the classical side (until 2026-09-20 they were handed to the fusion, 28 a frame
    from Frodo's pad, 0088_watch)."""
    det = _mode(monkeypatch, "hybrid-v2-first")
    monkeypatch.setitem(sys.modules, "gate_verdict_v2", _FakeVerdict("reject"))
    monkeypatch.setattr(det, "_observe_all_classical", lambda dets, img_bgr=None: [])
    assert det.observe_all(det.detect(frame), img_bgr=frame) == []


def test_hybrid_v2_first_keeps_v2s_verified_output_when_the_classical_finds_nothing(monkeypatch, frame):
    """...but v2's VERIFIED output that it did not ACCEPT (no trusted pose, so the
    classical stage ran) is still published when the classical finds nothing, rather
    than the frame going silent."""
    det = _mode(monkeypatch, "hybrid-v2-first")
    monkeypatch.setitem(sys.modules, "gate_verdict_v2", _FakeVerdict("uncertain"))
    monkeypatch.setattr(gd, "_v2_accepted", lambda obs: False)
    monkeypatch.setattr(det, "_observe_all_classical", lambda dets, img_bgr=None: [])
    obs = det.observe_all(det.detect(frame), img_bgr=frame)
    assert obs and all(o.method.startswith("v2+") for o in obs)
    assert all(gd._observation_verified(o) for o in obs)


def test_hybrid_v1_first_runs_the_classical_stage_first(monkeypatch, frame):
    """mode hybrid-v1-first: the classical fits go first and, on a frame they fit, are
    the whole answer -- v2 never gets a say."""
    det = _mode(monkeypatch, "hybrid-v1-first")
    monkeypatch.setattr(det, "_observe_all_classical", lambda dets, img_bgr=None: ["v1-obs"])
    monkeypatch.setattr(det, "detect_and_observe_v2",
                        lambda img: pytest.fail("v1 published; v2 must not run"))
    assert det.observe_all(det.detect(frame), img_bgr=frame) == ["v1-obs"]


def test_hybrid_v1_first_falls_through_to_v2(monkeypatch, frame):
    """...and where the classical fits publish nothing, v2 gets the frame. This is the
    near-gate case: on frames 1200-1240 of run 0112 the classical cascade publishes 0
    (every blob bbox-only with an unverified opening) and v2 returns 68."""
    det = _mode(monkeypatch, "hybrid-v1-first")
    monkeypatch.setattr(det, "_observe_all_classical", lambda dets, img_bgr=None: [])
    obs = det.observe_all(det.detect(frame), img_bgr=frame)
    assert obs and all(o.method.startswith("v2+") for o in obs), [o.method for o in obs]


def _cap_obs(n, trusted, x0=0.0, step=200.0, area=None):
    """n non-overlapping v2 observations, largest-area first."""
    out = []
    for i in range(n):
        x = x0 + i * step
        a = (area if area is not None else 100000.0) - i * 10.0
        o = _obs_at((x, 0.0, x + 100.0, 100.0), area=a, method="v2+pnp+outer")
        o.range_trusted = trusted
        o.reliable = trusted
        out.append(o)
    return out


def test_the_bearing_cap_keeps_the_largest_rays(monkeypatch):
    """The board offered 11-13 sightings a frame, 66-86 % of them pose-less
    v2+corners+mixed; MapFusion.offer then ran 24-41 % of wall time under the estimator
    lock, and its joint assignment takes only the four LARGEST-AREA sightings, so the
    fragments filled all four slots (board_vs_checkout.md 2.1-2.2)."""
    det = gd.GateDetector()
    monkeypatch.setattr(gd, "DET_V2_MAX_BEARING", 2)
    monkeypatch.setattr(gd, "DET_V2_MAX_SIGHTINGS", 6)
    obs = _cap_obs(9, trusted=False)
    out = det._v2_cap(obs)
    assert out == obs[:2], "the two largest rays, and no more"


def test_the_total_cap_bounds_the_frame(monkeypatch):
    det = gd.GateDetector()
    monkeypatch.setattr(gd, "DET_V2_MAX_BEARING", 2)
    monkeypatch.setattr(gd, "DET_V2_MAX_SIGHTINGS", 4)
    obs = _cap_obs(9, trusted=True)
    assert det._v2_cap(obs) == obs[:4]


def test_a_ranged_sighting_is_never_dropped_for_a_ray(monkeypatch):
    """Rules 1 and 2 only ever reach bearing-only rows; a trusted range survives them."""
    det = gd.GateDetector()
    monkeypatch.setattr(gd, "DET_V2_MAX_BEARING", 0)
    monkeypatch.setattr(gd, "DET_V2_MAX_SIGHTINGS", 6)
    rays = _cap_obs(4, trusted=False, x0=0.0)
    ranged = _cap_obs(2, trusted=True, x0=1000.0, area=5000.0)
    out = det._v2_cap(rays + ranged)
    assert out == ranged, [o.range_trusted for o in out]


def test_a_ray_on_a_blob_that_already_ranged_is_dropped(monkeypatch):
    """Two rows for one blob cost two of map_fusion's four joint slots and the second
    carries no range: bearing-only only where a trusted range was impossible."""
    det = gd.GateDetector()
    monkeypatch.setattr(gd, "DET_V2_MAX_BEARING", 2)
    monkeypatch.setattr(gd, "DET_V2_MAX_SIGHTINGS", 6)
    ranged = _obs_at((10.0, 10.0, 110.0, 110.0), area=10000.0, method="v2+pnp+trusted+outer")
    ray_same = _obs_at((12.0, 12.0, 112.0, 112.0), area=9000.0, method="v2+corners+mixed")
    ray_same.range_trusted = False
    ray_other = _obs_at((400.0, 10.0, 500.0, 110.0), area=8000.0, method="v2+corners+mixed")
    ray_other.range_trusted = False
    out = det._v2_cap([ranged, ray_same, ray_other])
    assert out == [ranged, ray_other]


def test_the_caps_off_are_a_no_op(monkeypatch):
    det = gd.GateDetector()
    monkeypatch.setattr(gd, "DET_V2_MAX_BEARING", -1)
    monkeypatch.setattr(gd, "DET_V2_MAX_SIGHTINGS", 0)
    obs = _cap_obs(9, trusted=False)
    assert det._v2_cap(obs) == obs


class _StubFilter(object):
    """gate_localize_filter_v2.LocalizeFilter's contract: update() returns a list of
    (usable, reason) aligned with the GateCorners it was given."""

    def __init__(self, answers):
        self.answers = answers
        self.seen = []

    def update(self, k, gcs, verdicts, fx, img_bgr=None, K=None):
        self.seen.append((k, list(gcs), [getattr(v, "label", v) for v in verdicts]))
        return list(self.answers)


def _v2_obs(bbox=(10.0, 10.0, 110.0, 110.0), trusted=True, verdict="gate"):
    o = _obs_at(bbox, area=10000.0, method="v2+pnp+trusted+outer")
    o.range_trusted = trusted
    o.reliable = trusted
    o.pose_trusted = trusted
    o.n_corners = 8
    o.verdict = verdict
    o.normal_body_xyz = np.array([1.0, 0.0, 0.0])
    o.uv8 = np.zeros((8, 2))
    o._v2_gc = object()
    return o


def test_the_localize_filter_demotes_a_refused_pose_to_bearing_only(monkeypatch):
    """gate_localize_filter_v2 on the FLIGHT path. Until 2026-09-20 its nine tests ran
    only in the offline tools (board_vs_checkout.md 1.6, H4) -- a 50-90 m range on a
    <= 30 m course went out range-trusted with a gate normal on it."""
    det = gd.GateDetector()
    monkeypatch.setattr(gd, "DET_V2_LOCALIZE_FILTER", True)
    o = _v2_obs()
    stub = _StubFilter([(False, "range=54.2")])
    monkeypatch.setattr(det, "_v2_filter", lambda: stub)
    out = det._v2_localize([o], None)
    assert out == [o], "nothing is DELETED here; the publish gate deletes"
    assert o.range_trusted is False, "a refused pose may not carry a trusted range"
    assert o.normal_body_xyz is None, "...nor an attitude update (H3)"
    assert o.localize_reason == "range=54.2"


def test_the_localize_filter_leaves_an_accepted_pose_alone(monkeypatch):
    det = gd.GateDetector()
    monkeypatch.setattr(gd, "DET_V2_LOCALIZE_FILTER", True)
    o = _v2_obs()
    monkeypatch.setattr(det, "_v2_filter", lambda: _StubFilter([(True, "ok hits=3")]))
    det._v2_localize([o], None)
    assert o.range_trusted is True and o.normal_body_xyz is not None
    assert o.localize_reason == "ok hits=3"


def test_the_localize_filter_never_touches_a_bearing_only_sighting(monkeypatch):
    """`passes_static`'s first refusal is `no_pose`, so used as an emission filter it
    would delete exactly the clipped and merged rings v2 exists to recover. It gates the
    RANGE, not the emission."""
    det = gd.GateDetector()
    monkeypatch.setattr(gd, "DET_V2_LOCALIZE_FILTER", True)
    o = _v2_obs(trusted=False)
    o.normal_body_xyz = None
    monkeypatch.setattr(det, "_v2_filter", lambda: _StubFilter([(False, "no_pose")]))
    out = det._v2_localize([o], None)
    assert out == [o] and o.range_trusted is False


def test_the_localize_filter_sees_every_candidate_including_the_unpublished(monkeypatch, frame):
    """It is STATEFUL (3 hits in a 10-frame window), so its tracks have to be built from
    what the detector saw, not from what survived the publish gate."""
    det = _mode(monkeypatch, "v2")
    monkeypatch.setattr(gd, "DET_V2_LOCALIZE_FILTER", True)
    monkeypatch.setitem(sys.modules, "gate_verdict_v2", _FakeVerdict("reject"))
    raw = det.detect_and_observe_v2(frame)
    assert raw, "the frame has candidates"
    stub = _StubFilter([(True, "ok hits=3")] * len(raw))
    monkeypatch.setattr(det, "_v2_filter", lambda: stub)
    assert det._v2_published(frame) == [], "every candidate is a reject: nothing published"
    assert stub.seen and len(stub.seen[0][1]) == len(raw), \
        "the filter must run BEFORE the publish gate, on every candidate"


def test_the_localize_filter_advances_one_frame_at_a_time(monkeypatch):
    det = gd.GateDetector()
    monkeypatch.setattr(gd, "DET_V2_LOCALIZE_FILTER", True)
    stub = _StubFilter([(True, "ok")])
    monkeypatch.setattr(det, "_v2_filter", lambda: stub)
    for _ in range(3):
        det._v2_localize([_v2_obs()], None)
    assert [s[0] for s in stub.seen] == [0, 1, 2]


def test_the_localize_filter_off_is_a_no_op(monkeypatch):
    det = gd.GateDetector()
    monkeypatch.setattr(gd, "DET_V2_LOCALIZE_FILTER", False)
    monkeypatch.setattr(det, "_v2_filter",
                        lambda: pytest.fail("the filter must not be built when it is off"))
    o = _v2_obs()
    det._v2_localize([o], None)
    assert o.range_trusted is True and o.localize_reason is None


def test_a_broken_localize_filter_does_not_silence_the_frame(monkeypatch):
    """A detector fault must not take the gate source down mid-flight."""
    class _Boom(object):
        def update(self, *a, **k):
            raise RuntimeError("boom")
    det = gd.GateDetector()
    monkeypatch.setattr(gd, "DET_V2_LOCALIZE_FILTER", True)
    monkeypatch.setattr(det, "_v2_filter", lambda: _Boom())
    o = _v2_obs()
    assert det._v2_localize([o], None) == [o]
    assert o.range_trusted is True


def _flight_cfg(monkeypatch, centre_red=False, dedup=False, min_hits=2, alpha=0.025):
    monkeypatch.setattr(gd, "DET_V2_FILTER_CENTRE_RED", centre_red)
    monkeypatch.setattr(gd, "DET_V2_FILTER_DEDUP", dedup)
    monkeypatch.setattr(gd, "DET_V2_FILTER_MIN_HITS", min_hits)
    monkeypatch.setattr(gd, "DET_V2_FILTER_REPROJ_ALPHA", alpha)
    return gd.localize_config()


def test_the_colour_tests_are_all_off_by_default(monkeypatch):
    """The three CENTRE tests reject gate 1 at 8 m whenever gate 2 fills its opening -- the
    pad, the takeoff and the hover of every course start ("center red is eliminating good
    gates and frames", field, 2026-09-20). `hole_clear_coverage`'s own docstring expects a
    gate seen THROUGH the opening to read ~0.9 because it is an island; a gate that FILLS
    the opening is not an island and the test cannot tell it from a barrier.

    `ring_red_min` joined them the same evening: segmentation already established red
    membership (a candidate IS a red-dominant blob), and over 11 flight sessions the ring
    test refused 114 poses, ALL 68 of those with a classical fit on the blob agreeing with
    v1's own range, for ZERO POISON -- reports/v1v2_integ/demotions.md 1."""
    glf = pytest.importorskip("gate_localize_filter_v2")
    c, d = _flight_cfg(monkeypatch), glf.LocalizeConfig()
    assert c.hole_red_max > 1e5 and c.red_margin_min < -1e5 and c.hole_clear_min == 0.0
    assert c.ring_red_min < -1e5
    assert glf.colour_tests_active(c) is False, "the whole block must be skippable"
    assert glf.colour_tests_active(d) is True, "and every other caller keeps it"
    # and nothing GEOMETRIC moved (the reprojection bar has its own flag and its own
    # test below; it is not part of the colour family)
    for f in ("range_min_m", "range_max_m", "min_confirmed",
              "size_agree_frac", "max_normal_tilt", "window", "require_verdict_gate"):
        assert getattr(c, f) == getattr(d, f), f


def test_the_colour_tests_come_back_on_request(monkeypatch):
    """DET_V2_FILTER_CENTRE_RED=1 is how the old tests return for a comparison against the
    segmentation-hollowness replacement built in the C++."""
    glf = pytest.importorskip("gate_localize_filter_v2")
    c = _flight_cfg(monkeypatch, centre_red=True, dedup=True, min_hits=3, alpha=0.0)
    assert c == glf.LocalizeConfig()
    assert glf.colour_tests_active(c) is True


def test_no_colour_stats_is_not_a_refusal_when_nothing_is_asked(monkeypatch):
    """With every colour threshold neutralised the block's only remaining refusal is
    `no_colour_stats` -- a refusal for a MISSING INPUT that nothing is going to read. It
    cost 232 poses over 11 sessions, 16 of its 17 with a classical fit consistent with v1."""
    glf = pytest.importorskip("gate_localize_filter_v2")
    assert glf.colour_tests_active(_flight_cfg(monkeypatch)) is False


def test_the_dedup_is_off_because_map_fusion_does_it(monkeypatch):
    """MapFusion.offer keeps one sighting per MAP GATE after association; the filter's
    version asks only whether two boxes overlap in the image, and runs without the map."""
    pytest.importorskip("gate_localize_filter_v2")
    assert _flight_cfg(monkeypatch).dedup is False
    assert _flight_cfg(monkeypatch, dedup=True).dedup is True


def test_persistence_is_two_of_ten_and_still_on(monkeypatch):
    """Down from 3 (87 % of its refusals agreed with v1's own range, 6 were POISON), NOT
    off: while the estimator is lost, association is off and Reloc tests nothing against
    the map, so persistence is the only thing standing there."""
    pytest.importorskip("gate_localize_filter_v2")
    c = _flight_cfg(monkeypatch)
    assert (c.min_hits, c.window) == (2, 10)
    assert c.min_hits >= 1, "persistence is never removed outright"


def test_the_banner_names_the_colour_and_dedup_state(monkeypatch):
    pytest.importorskip("gate_localize_filter_v2")
    monkeypatch.setattr(gd, "DET_V2_LOCALIZE_FILTER", True)
    _flight_cfg(monkeypatch)
    s = gd.localize_filter_state()
    assert "colour tests ALL OFF" in s and "dedup OFF" in s, s
    _flight_cfg(monkeypatch, centre_red=True, dedup=True, min_hits=3)
    s = gd.localize_filter_state()
    assert "colour tests ON" in s and "dedup ON" in s, s


def test_localize_filter_state_says_what_is_in_the_loop(monkeypatch):
    """The console banner's third field. It may say 'off', it may not say nothing."""
    monkeypatch.setattr(gd, "DET_V2_LOCALIZE_FILTER", False)
    assert gd.localize_filter_state().startswith("off")
    monkeypatch.setattr(gd, "DET_V2_LOCALIZE_FILTER", True)
    s = gd.localize_filter_state()
    import gate_localize_filter_v2 as glf
    # the WINDOW, not a number: it moved twice on 2026-09-20 and the banner has to follow
    # it, which is the whole point of printing it.
    assert s.startswith("on in ") and (
        "range 2-%g m" % glf.LocalizeConfig().range_max_m) in s, s


def test_V1pV2_keeps_every_classical_fit(monkeypatch, frame):
    """mode V1pV2: the classical list comes back WHOLE. This is the FLOOR = 0
    guarantee -- hybrid-v2-first took 24-50 % of frames off the classical stage for
    7-22 % of the ranged fixes (board_vs_checkout.md SS2.3, runs 0124/0126/0127)."""
    det = _mode(monkeypatch, "V1pV2")
    v1 = [_obs_at((10.0, 10.0, 110.0, 110.0), area=10000.0)]
    monkeypatch.setattr(det, "_observe_all_classical", lambda dets, img_bgr=None: list(v1))
    out = det.observe_all(det.detect(frame), img_bgr=frame)
    assert v1[0] in out, "a classical fit was displaced"


def test_V1pV2_drops_v2_on_a_blob_v1_already_RANGED(monkeypatch, frame):
    """Both stages RANGE the same blob -> v1 is published, v2's copy is dropped."""
    det = _mode(monkeypatch, "V1pV2")
    v1 = _obs_at((10.0, 10.0, 110.0, 110.0), area=10000.0)
    v2 = _obs_at((12.0, 12.0, 112.0, 112.0), area=10000.0, method="v2+pnp+trusted+outer")
    monkeypatch.setattr(det, "_observe_all_classical", lambda dets, img_bgr=None: [v1])
    monkeypatch.setattr(det, "_v2_published", lambda img: [v2])
    assert det.observe_all(det.detect(frame), img_bgr=frame) == [v1]


def test_V1pV2_adds_a_range_to_a_blob_v1_could_only_bear(monkeypatch, frame):
    """v1 has said "a gate is there and I cannot range it". v2's range is the thing v1
    is missing, and v1's own row still goes out, so it cannot cost a fix. Dropping these
    too cost V1pV2 two thirds of its GAIN (28 against hybrid-v1-first's 97 over
    the nine sessions, reports/v1v2_flightpath)."""
    det = _mode(monkeypatch, "V1pV2")
    v1 = _obs_at((10.0, 10.0, 110.0, 110.0), area=10000.0)
    v1.range_trusted = False
    v2 = _obs_at((12.0, 12.0, 112.0, 112.0), area=9000.0, method="v2+pnp+trusted+outer")
    monkeypatch.setattr(det, "_observe_all_classical", lambda dets, img_bgr=None: [v1])
    monkeypatch.setattr(det, "_v2_published", lambda img: [v2])
    assert det.observe_all(det.detect(frame), img_bgr=frame) == [v1, v2]


def test_V1pV2_drops_a_second_bearing_on_one_blob(monkeypatch, frame):
    """Two rays on one blob is one more of map_fusion's four joint slots for nothing."""
    det = _mode(monkeypatch, "V1pV2")
    v1 = _obs_at((10.0, 10.0, 110.0, 110.0), area=10000.0)
    v1.range_trusted = False
    v2 = _obs_at((12.0, 12.0, 112.0, 112.0), area=9000.0, method="v2+corners+mixed")
    v2.range_trusted = False
    monkeypatch.setattr(det, "_observe_all_classical", lambda dets, img_bgr=None: [v1])
    monkeypatch.setattr(det, "_v2_published", lambda img: [v2])
    assert det.observe_all(det.detect(frame), img_bgr=frame) == [v1]


def test_V1pV2_adds_v2_on_a_blob_v1_missed(monkeypatch, frame):
    """...and the far/occluded gate in the SAME frame, which v1 did not fit, is added.
    A frame-level hybrid-v1-first cannot do this: it never runs v2 at all here."""
    det = _mode(monkeypatch, "V1pV2")
    v1 = _obs_at((10.0, 10.0, 110.0, 110.0), area=10000.0)
    v2 = _obs_at((400.0, 200.0, 430.0, 230.0), area=900.0, method="v2+pnp+trusted+outer")
    monkeypatch.setattr(det, "_observe_all_classical", lambda dets, img_bgr=None: [v1])
    monkeypatch.setattr(det, "_v2_published", lambda img: [v2])
    out = det.observe_all(det.detect(frame), img_bgr=frame)
    assert out == [v1, v2], "largest-area-first, v1 kept, v2 added"


def test_V1pV2_is_v2_when_the_classical_stage_is_blank(monkeypatch, frame):
    det = _mode(monkeypatch, "V1pV2")
    monkeypatch.setattr(det, "_observe_all_classical", lambda dets, img_bgr=None: [])
    obs = det.observe_all(det.detect(frame), img_bgr=frame)
    assert obs and all(o.method.startswith("v2+") for o in obs), [o.method for o in obs]


def test_the_classical_stage_gets_contours_not_v2_stubs(monkeypatch, frame):
    """Under DET_CORNERS_V2 detect() returns contour-less stubs, so a hybrid's
    classical stage must re-segment through _detect_hsv -- what gate_hold does."""
    det = _mode(monkeypatch, "hybrid-v1-first")
    stubs = det.detect(frame)
    assert stubs and all(d.contour is None for d in stubs), "detect() gives v2 stubs here"
    got = det._classical_dets(stubs, frame)
    assert got and all(d.contour is not None for d in got), "the cascade needs contours"


def test_v2_output_goes_through_the_publish_gate_on_the_map_path(monkeypatch, frame):
    """The map path publishes v2's output through the same gate as the classical's
    (DET_VERIFIED_ONLY -> _observation_verified): a reject does not reach the fusion.
    For one night it did, on the reasoning that map_fusion's own gating stands behind
    it; Frodo's pad measured 28 sightings and 32 ms of offer_ms a frame (0088_watch),
    2 and 3 ms with the gate (0089_watch). The flag off restores the raw output."""
    det = _mode(monkeypatch, "v2")
    monkeypatch.setitem(sys.modules, "gate_verdict_v2", _FakeVerdict("reject"))
    assert det.observe_all(det.detect(frame), img_bgr=frame) == []
    monkeypatch.setattr(gd, "DET_VERIFIED_ONLY", False)
    obs = det.observe_all(det.detect(frame), img_bgr=frame)
    assert obs, "with the gate off, the raw output (rejects included) is what the fusion gets"
    assert all(o.verdict == "reject" for o in obs)


def test_native_detector_inherits_the_v2_dispatch():
    """The native GateDetector must NOT define observe_all, or a --gate-map run
    silently flies the classical cascade with v2 never reached. PREFLIGHT's
    `native modules` check asserts the same thing on the board; this runs on the
    laptop and needs no .so built."""
    gn = pytest.importorskip("gate_native")
    try:
        cls = gn.native_class(gd)
    except Exception as e:                              # noqa: BLE001  no build here
        pytest.skip("native detector class not constructible here: %s" % e)
    assert "observe_all" not in vars(cls), \
        "the native class overrides observe_all: --gate-map would not reach v2"
    assert "_observe_all_classical" in vars(cls), \
        "the native class must supply the v1 cascade under its own name"
    assert cls.observe_all is gd.GateDetector.observe_all


def test_the_reprojection_bar_is_noise_plus_a_fraction_of_the_side(monkeypatch):
    """max(k*sigma, alpha*side): a PIXEL noise floor and a FRACTIONAL shape tolerance.

    Corner localisation noise is set by the blur and the threshold and does not shrink with
    the gate (sigma 1.402 px measured over 848 side fits, stage1_contour_quad.md 9.1);
    model error -- lens residual, a gate not exactly planar -- is a fraction of the figure
    and grows with it. A single constant cannot be both. The bar in force before
    2026-09-20 evening was 2.0 px in practice, against the CLASSICAL detector's own 8.0 px
    (gate_detector._MAX_REPROJ_ERR_PX), and it refused 397 poses that agreed with v1's own
    range to within 5 %.
    """
    pytest.importorskip("gate_localize_filter_v2")
    c = _flight_cfg(monkeypatch)
    floor = gd.DET_V2_FILTER_REPROJ_K * gd.DET_V2_FILTER_REPROJ_SIGMA_PX
    assert c.max_reproj_px == floor and c.multi_fit_px == floor, (
        "the noise floor does not know how many corners were fitted")
    assert c.reproj_side_frac == 0.025
    bar = lambda side: max(c.multi_fit_px, c.reproj_side_frac * side)
    assert bar(60) == pytest.approx(2.8)      # small gate: the noise floor rules
    assert bar(600) == pytest.approx(15.0)    # near gate: the fraction rules
    assert bar(60) < 8.0, "still tighter than v1 where v1's flat bar is loose"
    assert bar(600) > 8.0, "and looser than v1 where v1's flat bar is tight"


def test_the_reprojection_bar_can_be_put_back(monkeypatch):
    """ALPHA=0 restores the module's own bar, for a comparison."""
    glf = pytest.importorskip("gate_localize_filter_v2")
    c = _flight_cfg(monkeypatch, alpha=0.0)
    d = glf.LocalizeConfig()
    for f in ("max_reproj_px", "multi_fit_px", "reproj_side_frac"):
        assert getattr(c, f) == getattr(d, f), f


def test_the_three_measured_rules_default_to_the_module_s_own_values(monkeypatch):
    """The knobs exist to PRICE these rules, not to change them.

    `localize_reason` records the FIRST test that refuses a pose, so a per-reason census
    says which test spoke first, not which one is binding -- measured: rebuilding the
    reprojection bar on such a census recovered nothing, because the poses it stopped
    refusing were refused again by these three (demotions.md 16, 23). Each therefore has
    to be removable from the PIPELINE, and each must default to exactly what
    gate_localize_filter_v2 itself says.
    """
    glf = pytest.importorskip("gate_localize_filter_v2")
    c, d = _flight_cfg(monkeypatch), glf.LocalizeConfig()
    assert c.max_normal_tilt == d.max_normal_tilt == 0.45
    assert c.min_confirmed == d.min_confirmed == 4
    assert c.require_verdict_gate is d.require_verdict_gate is True


def test_each_measured_rule_can_be_taken_out_of_the_pipeline(monkeypatch):
    monkeypatch.setattr(gd, "DET_V2_FILTER_NORMAL_TILT", 0.0)
    monkeypatch.setattr(gd, "DET_V2_FILTER_MIN_CONFIRMED", 0)
    monkeypatch.setattr(gd, "DET_V2_FILTER_REQUIRE_GATE", False)
    c = _flight_cfg(monkeypatch)
    # 0 means OFF for the tilt bound: |normal_cam[1]| is a unit-vector component, so no
    # pose can exceed a bound this large.
    assert c.max_normal_tilt >= 1.0
    assert c.min_confirmed == 0
    assert c.require_verdict_gate is False
