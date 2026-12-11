"""The gate-9 rigid stack in C++ (native/detector_v2/stack_rigid.cpp, stack_stage.cpp) against its Python reference
(gate_nine_rigid.py, gate_nine_stage.py), on the same inputs.

  1. Synthetic stacks (six poses, noiseless and 1 px noise): the same verdict and reason, the same corners kept,
     the pose to 1e-6, the covariance to 1e-6 relative.
  2. The 130 real camera frames of 0185's gate-9 pass (candidates_0185_gate_nine.json.gz: v2's candidates and the learned
     net's instances of each frame, with gravity from the run's estimate): the same on every frame, for both sources.
     The number of frames each source gets an accepted joint fit on is pinned.
  3. The stage: the stack's sighting and the rows it replaces, C++ against Python, to 1e-6 m.
  4. Speed: the C++ solve's median over the 130 frames.

Needs the built _gate_v2_native (native/build.sh detector_v2). Skipped, loudly, when it is not there.
"""
import gzip
import json
import math
import os
import time
import types

import numpy as np
import pytest

import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:
    params.override({"AIGP_DRONE": "gollum"}, "test: test_stack_rigid_native")

HERE = os.path.dirname(os.path.abspath(__file__))

import gate_nine_rigid as G                           # noqa: E402
import gate_nine_stage as S                           # noqa: E402
import test_gate_nine_rigid as T                      # noqa: E402

try:
    import _gate_v2_native as N
    HAVE = hasattr(N, "stack_find")
except ImportError:
    N, HAVE = None, False

pytestmark = pytest.mark.skipif(not HAVE, reason="_gate_v2_native with stack_find is not built: native/build.sh detector_v2")

K = T.gollum_tap_k()
CFG = G.StackConfig()
FIXTURE = os.path.join(HERE, "candidates_0185_gate_nine.json.gz")


def to_native(sets):
    return [(np.asarray(s.uv8, float).reshape(8, 2), np.asarray(s.vis8, float), list(s.src8), np.asarray(s.bbox, float)) for s in sets]


def compare(py_fit, py_why, cx, label):
    """Python's (fit, reason) against the binding's dict; asserts equal, returns the C++ fit dict."""
    assert cx["accepted"] == (py_why == "ok"), "%s: accepted C++ %s (%s) vs Python %s (%s)" % (label, cx["accepted"], cx["reason"], py_why == "ok", py_why)
    assert cx["reason"] == py_why, "%s: reason C++ %r vs Python %r" % (label, cx["reason"], py_why)
    f = cx["fit"]
    assert bool(f["has_pose"]) == (py_fit is not None and py_fit.tvec is not None), "%s: pose presence" % label
    if f["has_pose"]:
        assert list(f["obs_ids"]) == [int(i) for i in py_fit.obs_ids], "%s: corners kept differ: C++ %s vs Python %s" % (label, list(f["obs_ids"]), py_fit.obs_ids.tolist())
        assert list(f["obs_set"]) == [int(i) for i in py_fit.obs_set], "%s: candidates of the corners differ" % label
        dt = float(np.max(np.abs(np.array(f["t"]) - py_fit.tvec)))
        dR = float(np.max(np.abs(np.array(f["R"]) - py_fit.R)))
        dc = float(np.max(np.abs(np.array(f["cov6"]) - py_fit.cov6)) / max(np.max(np.abs(py_fit.cov6)), 1e-12))
        assert dt < 1e-6 and dR < 1e-6, "%s: pose C++ vs Python: dt %.2e m, dR %.2e" % (label, dt, dR)
        assert dc < 1e-6, "%s: covariance relative difference %.2e" % (label, dc)
        assert abs(f["rms_px"] - py_fit.rms_px) < 1e-6 and f["n_sets_used"] == py_fit.n_sets_used and f["n_relabelled"] == py_fit.n_relabelled, label
        assert bool(f["ambiguous"]) == bool(py_fit.ambiguous), label
        if py_why == "ok":
            assert f["anchor"] == py_fit.anchor, label
    return f


def py_solve(sets, down, k=K, dist=None):
    return G.find_stack(sets, k, dist, down, CFG)


def cx_solve(sets, down, k=K, dist=None):
    return N.stack_find(to_native(sets), k, dist, down, S.solver_dict(CFG))


def test_synthetic_stacks_agree():
    rng = np.random.default_rng(11)
    n_ok = 0
    for dist, az in ((6.0, 0.0), (8.0, 0.0), (8.0, 20.0), (10.0, -15.0), (5.0, 0.0), (3.0, 0.0)):
        R, t, down = T.pose(dist, az)
        for noise in (0.0, 1.0):
            sets = T.stack_sets(R, t, noise=noise, rng=rng)
            fit, why = py_solve(sets, down)
            cx = cx_solve(sets, down)
            compare(fit, why, cx, "range %g az %g noise %g" % (dist, az, noise))
            n_ok += why == "ok"
    assert n_ok == 8, "expected 8 of 12 synthetic frames to give an accepted joint fit (2 each at 6, 8, 8@20, 10@-15 m; 5 m has two top corners and a wide sigma, 3 m none), got %d" % n_ok


def load_fixture():
    with gzip.open(FIXTURE, "rt") as fh:
        d = json.load(fh)

    def cs(j):
        uv = np.array([[np.nan if v is None else v for v in p] for p in j["uv8"]], float)
        return G.CornerSet(uv, np.array(j["vis8"], int), tuple(j["src8"]), tuple(j["bbox"]), "")
    return [(f["cf"], np.array(f["down_cv"], float), [cs(j) for j in f["v2"]], [cs(j) for j in f["net"]]) for f in d["frames"]]


def test_real_frames_agree():
    import gate_detector as gd
    dist = np.asarray(gd.DIST_COEFFS, float).reshape(-1)
    Kt = np.asarray(T.gollum_tap_k(), float)
    frames = load_fixture()
    assert len(frames) == 130, len(frames)
    n = {"v2": 0, "net": 0}
    t_cx = []
    for cf, down, v2, net in frames:
        for name, sets in (("v2", v2), ("net", net)):
            if not sets:
                continue
            fit, why = py_solve(sets, down, k=Kt, dist=dist)
            t0 = time.process_time()
            cx = cx_solve(sets, down, k=Kt, dist=dist)
            t_cx.append(1e3 * (time.process_time() - t0))
            compare(fit, why, cx, "frame %d %s" % (cf, name))
            n[name] += why == "ok"
    # the numbers this fixture gives: pinned, so a change in either implementation reads as a change
    assert n["net"] == 53, "net: accepted joint fits on %d of the 130 frames (measured 53)" % n["net"]
    assert n["v2"] == 2, "v2: accepted joint fits on %d of the 130 frames (measured 2)" % n["v2"]
    med = float(np.median(t_cx))
    assert med < 20.0, "C++ find_stack median CPU %.2f ms" % med
    print("C++ find_stack CPU time on the 130 real frames: median %.2f ms, p90 %.2f ms, max %.2f ms" % (med, np.percentile(t_cx, 90), max(t_cx)))


def test_stage_agrees():
    import gate_detector as gd
    Kg, R, t, down, sets = T.stage_case(gd)
    pos_b = T.expected_body(gd, t)
    box = (sets[0].bbox[0] - 5, sets[0].bbox[1] - 5, sets[1].bbox[2] + 5, sets[0].bbox[3] + 5)
    rows_py = [T.row(gd, pos_b * 1.17, box), T.row(gd, pos_b + np.array([0.03, 0.0, 0.02]), box, method="v2+pnp+trusted+outer", sigma=0.05),
               T.row(gd, pos_b + np.array([0.0, 3.5, 0.0]), box), T.row(gd, pos_b * 1.17, (box[2] + 50, box[1], box[2] + 300, box[3]))]
    rows_cx = [dict(pos=list(o.pos_body_xyz), normal=list(o.normal_body_xyz), range_trusted=True, range_sigma=o.range_sigma_m,
                    reproj_px=o.reproj_error_px, area_px=o.area_px, method=o.method, bbox=tuple(o.bbox_used)) for o in rows_py]
    up = types.SimpleNamespace(down_cv=down)
    out_py = S.apply(gd, rows_py, [T.fake_gc(s) for s in sets], up, suppress=True)
    cfg = S.stage_dict(gd)
    cfg["enabled"] = True
    applied, out_cx, stats = N.stack_stage(to_native(sets), rows_cx, Kg, np.asarray(gd.DIST_COEFFS, float).reshape(-1), down, cfg,
                                           float(gd.CAMERA_TILT), np.asarray(gd.CAM_OFFSET_BODY, float), float(gd.FAR_PUBLISH_MAX_RANGE_M))
    assert applied and len(out_cx) == len(out_py) == 5, (applied, len(out_cx), len(out_py))
    assert stats["fits"] == 1 and stats["replaced"] == 1 and stats["agreeing"] == 1, stats
    for i, (op, oc) in enumerate(zip(out_py, out_cx)):
        d = float(np.max(np.abs(np.array(oc["pos"]) - np.asarray(op.pos_body_xyz))))
        assert d < 1e-6, "row %d (%s): position C++ vs Python differs by %.2e m" % (i, op.method, d)
        assert oc["method"] == op.method
        if hasattr(op, "external_pose_cov"):
            dc = float(np.max(np.abs(np.array(oc["pose_cov"]).reshape(3, 3) - op.external_pose_cov[0])))
            assert dc < 1e-9, "row %d covariance differs by %.2e m^2" % (i, dc)
            assert abs(oc["range_sigma"] - op.range_sigma_m) < 1e-9
        assert (("replaced" in oc["note"]) == ("replaced" in (getattr(op, "localize_reason", None) or ""))), i


def test_stack_cov_with_pose_cov_on_agrees():
    """DET_V3_STACKED_RIGID and --gate-map-pose-cov BOTH on (both default off): the covariance a stack row carries into
    the fusion is the same in Python and C++. C++: the frame driver annotates every sighting and then the stack stage
    overwrites the covariance of the rows it made or replaced (frame_driver.cpp), so a stack row leaves with the stack's
    joint covariance -- what `stack_stage` returns here. Python: the stage leaves the joint covariance on the observation
    as `external_pose_cov`, and the annotator (pose_uncertainty.PoseUncertainty.for_observation, built from the board's
    noise file) must pass it through to map_fusion.Sighting.from_observation. Until 2026-10-18 the stage wrote
    `pose_cov_body`, which the annotator never read: the Python stack rows carried the annotator's own covariance (or
    none) while C++ carried the joint one."""
    import gate_detector as gd
    import map_fusion as mf
    import pose_uncertainty as pu
    Kg, R, t, down, sets = T.stage_case(gd)
    pos_b = T.expected_body(gd, t)
    box = (sets[0].bbox[0] - 5, sets[0].bbox[1] - 5, sets[1].bbox[2] + 5, sets[0].bbox[3] + 5)
    rows_py = [T.row(gd, pos_b * 1.17, box), T.row(gd, pos_b + np.array([0.03, 0.0, 0.02]), box, method="v2+pnp+trusted+outer", sigma=0.05),
               T.row(gd, pos_b + np.array([0.0, 3.5, 0.0]), box), T.row(gd, pos_b * 1.17, (box[2] + 50, box[1], box[2] + 300, box[3]))]
    rows_cx = [dict(pos=list(o.pos_body_xyz), normal=list(o.normal_body_xyz), range_trusted=True, range_sigma=o.range_sigma_m,
                    reproj_px=o.reproj_error_px, area_px=o.area_px, method=o.method, bbox=tuple(o.bbox_used)) for o in rows_py]
    up = types.SimpleNamespace(down_cv=down)
    out_py = S.apply(gd, rows_py, [T.fake_gc(s) for s in sets], up, suppress=True)
    cfg = S.stage_dict(gd)
    cfg["enabled"] = True
    applied, out_cx, stats = N.stack_stage(to_native(sets), rows_cx, Kg, np.asarray(gd.DIST_COEFFS, float).reshape(-1), down, cfg,
                                           float(gd.CAMERA_TILT), np.asarray(gd.CAM_OFFSET_BODY, float), float(gd.FAR_PUBLISH_MAX_RANGE_M))
    assert applied and len(out_cx) == len(out_py) == 5, (applied, len(out_cx), len(out_py))
    unc = pu.from_noise_file(os.path.join(HERE, "corner_noise_pq2.json"))
    n_stack = 0
    for i, (op, oc) in enumerate(zip(out_py, out_cx)):
        if "pose_cov" not in oc:
            continue                                   # a row the stack did not touch: the annotator's alone, both sides
        n_stack += 1
        s = mf.Sighting.from_observation(op, 1.0, frame=0, det=i, unc=unc)
        want = np.array(oc["pose_cov"], float).reshape(3, 3)
        assert s.pos_cov_body is not None, "row %d (%s): C++ carries the stack's covariance, Python none" % (i, op.method)
        dc = float(np.max(np.abs(s.pos_cov_body - want)))
        assert dc < 1e-9, ("row %d (%s): Python's covariance differs from C++'s by %.2e m^2 (Python diag %s, C++ diag %s)"
                           % (i, op.method, dc, np.diag(s.pos_cov_body), np.diag(want)))
        assert s.normal_sigma is not None and abs(s.normal_sigma - oc["normal_sigma"]) < 1e-12, \
            "row %d: normal sigma Python %s, C++ %s" % (i, s.normal_sigma, oc["normal_sigma"])
    # the stack's own sighting and the one row it replaced (test_stage_agrees: fits 1, replaced 1)
    assert n_stack == 2, "rows carrying the stack's covariance: %d (expected 2: its own sighting and the replaced row)" % n_stack


def test_select_sets_agrees():
    cfg = S.solver_dict(G.StackConfig(max_sets=4))
    gcfg = G.StackConfig(max_sets=4)
    n_cut = 0
    for cf, down, v2, net in load_fixture():
        for name, sets in (("v2", v2), ("net", net)):
            if len(sets) < 2:
                continue
            py = G.select_sets(sets, gcfg)
            cx = list(N.stack_select(to_native(sets), cfg))
            assert py == cx, "frame %d %s: Python keeps %s, C++ %s" % (cf, name, py, cx)
            n_cut += len(sets) > 4
    assert n_cut == 217, "frames the cap cuts at 4: %d (measured 217)" % n_cut


def test_stage_cpu_time_with_the_cap():
    """The stage as the frame driver calls it, over the 130 real frames of each source, the cap at its default."""
    import gate_detector as gd
    dist = np.asarray(gd.DIST_COEFFS, float).reshape(-1)
    Kt = np.asarray(T.gollum_tap_k(), float)
    cfg = S.stage_dict(gd)
    cfg["enabled"] = True
    t_cx = []
    for cf, down, v2, net in load_fixture():
        for sets in (v2, net):
            if len(sets) < 2:
                continue
            t0 = time.process_time()
            N.stack_stage(to_native(sets), [], Kt, dist, down, cfg, float(gd.CAMERA_TILT), np.asarray(gd.CAM_OFFSET_BODY, float), 18.0)
            t_cx.append(1e3 * (time.process_time() - t0))
    print("C++ stack stage CPU time, cap %d sets: median %.2f ms, p90 %.2f ms, max %.2f ms over %d solves"
          % (cfg["solver"]["max_sets"], np.median(t_cx), np.percentile(t_cx, 90), max(t_cx), len(t_cx)))
    # a loaded machine spikes single calls (this one ran at load average 119 of 32 cores): the median and p90 are the bar
    med, p90 = float(np.median(t_cx)), float(np.percentile(t_cx, 90))
    assert med < 15.0 and p90 < 40.0, "CPU time median %.1f ms, p90 %.1f ms (measured 2.4-2.7 and 9-10 ms; not measured on the Jetson)" % (med, p90)
