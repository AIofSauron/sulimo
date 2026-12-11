#!/usr/bin/env python3
"""tools/replay/v1pv2_frames.py: the adapter's conversions, and its parity with the 0185 baseline.

    python3 tools/replay/test_v1pv2_frames.py                 the units, and the first 300 fed frames
    python3 tools/replay/test_v1pv2_frames.py --full          every one of the 4534 frames the replay fed
    python3 -m pytest tools/replay/test_v1pv2_frames.py       the units, and the first 300 fed frames

The parity: the adapter in schedule mode, given exactly the frames the 0185 replay fed its detector
(tools/replay/data/gollum_0185.frames_fed.csv.gz, written by `run.py check gollum_0185
--frames-fed DIR` on the tree whose check is SAME), must give every row of the regression baseline's
mapgate.csv.gz (10506) as repr text on (method, range_m, az_deg, el_deg, reproj_px, nx, ny, nz),
after the replay's own pad pitch (its run's meta.json camera_pitch.delta_deg, PAD_PITCH_DEG below),
and nothing that mapgate does not have on the frames it logged.

Linux / WSL with the native modules built and gollum/0185_auto (with its meta.json) under the
recorded runs' root (local.yaml `flightlogs:`, or --flightlogs DIR). The parity skips otherwise.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "tools"))

import v1pv2_frames as V  # noqa: E402

FRAMES_FED = os.path.join(HERE, "data", "gollum_0185.frames_fed.csv.gz")
BASELINE = os.path.join(REPO, "regression", "baseline", "gollum_0185")
# the 0185 replay's pad pitch: runs/0001_auto/meta.json camera_pitch.delta_deg of `run.py check
# gollum_0185 --keep DIR` (docs/testing/replay.md: "+3.49 deg" on the pad)
PAD_PITCH_DEG = 3.489558244208894

# Measured by the full run (python3 tools/replay/test_v1pv2_frames.py --full), each an exact count:
FULL = dict(fed=4534, mapgate=10506, exact=10506, approx=0, unmatched=0, unjoined=0, not_offered=54)
PREFIX_FRAMES = 300
PREFIX = dict(exact=625, approx=0, unmatched=0, unjoined_in_prefix=0, not_offered=51)


# -------------------------------------------------------------------- units --------
def test_to_1920():
    # cv2.resize INTER_LINEAR 1920 -> 960: tap pixel centre u is source 2u + 0.5
    assert V.to_1920(0.0) == 0.5, V.to_1920(0.0)
    assert V.to_1920(479.75) == 960.0, V.to_1920(479.75)
    assert V.to_1920(959.5) == 1919.5, V.to_1920(959.5)
    assert math.isnan(V.to_1920(float("nan")))


def test_slot_set():
    got = {m: V.slot_set(m) for m in ("hsv+edges+solvepnp", "hsv+solvepnp", "hsv+inner-solvepnp",
                                      "hsv+chamfer", "hsv+partial", "hsv+nf-pair", "hsv+centroid")}
    assert got == {"hsv+edges+solvepnp": "outer", "hsv+solvepnp": "outer", "hsv+inner-solvepnp": "inner",
                   "hsv+chamfer": "", "hsv+partial": "", "hsv+nf-pair": "", "hsv+centroid": ""}, got


def test_src_of():
    assert [V.src_of("hsv+partial", False), V.src_of("hsv+solvepnp", False), V.src_of("v2+pnp+trusted+outer", True)] \
        == ["partial", "classical", "v2"]


def test_calibration_by_run_number():
    arch = os.path.join(REPO, "calibration/gollum/archive/2026-09-21_before_recal/camera_intrinsics.json")
    assert V.calibration_for("gollum", 169) == arch
    assert V.calibration_for("gollum", 140) == arch
    assert V.calibration_for("gollum", 179) is None          # the live file from 0179
    assert V.calibration_for("gollum", 185) is None
    assert V.calibration_for("frodo", 142) is None           # Frodo's K did not change
    assert os.path.isfile(arch), arch


# ------------------------------------------------------------------- parity --------
def _skip_reason():
    try:
        import _gate_native  # noqa: F401
        import _gate_v2_native  # noqa: F401
    except ImportError as e:
        return f"native modules: {e}"
    import localcfg
    root = localcfg.flightlogs(None, required=False)
    run = os.path.join(root or "", "gollum", "0185_auto")
    if not os.path.isfile(os.path.join(run, "camera.mkv")):
        return f"no recording: {run}"
    if V.read_meta(run) is None:
        return f"{run}: no meta.json (tools/replay/rebuild_meta.py --first-frame 30, docs/testing/replay.md)"
    return None


def parity(max_frames=None):
    """Counts of the schedule-mode adapter against the baseline's mapgate."""
    import localcfg
    run = os.path.join(localcfg.flightlogs(None), "gollum", "0185_auto")
    res = V.run(run, None, mode="schedule", frames_fed=FRAMES_FED, replay_dir=BASELINE,
                pad_pitch_deg=PAD_PITCH_DEG, max_frames=max_frames, write=False, quiet=True)
    rows, joiner = res["rows"], res["joiner"]
    pub = [r for r in rows if r["published"]]
    c = {k: 0 for k in ("exact", "approx", "unmatched", "not_offered", "not_fed")}
    for r in pub:
        if r["map_join"] in ("exact", "approx"):
            c[r["map_join"]] += 1
        else:
            c[r["map_status"]] = c.get(r["map_status"], 0) + 1
    done = {V.cell(r["t_cap_s"]) for r in res["frames"]}
    c["unjoined_in_prefix"] = sum(1 for t, _ in joiner.unjoined() if t in done)
    c["unjoined"] = len(joiner.unjoined())
    c["mapgate"] = sum(len(v) for v in joiner.rows.values())
    c["fed"] = res["stats"]["frames_fed"]
    c["processed"] = res["stats"]["frames_processed"]
    c["published"] = len(pub)
    return c


def test_cov_columns_carry_external_pose_cov():
    """--pose-cov: a fix that brings its own covariance (pose_uncertainty reason "external": the amodal fallback's pose fixes,
    the gate-9 stack stage) gets its cov_* columns, as the live path's Sighting.from_observation takes it; with
    no annotator they stay nan."""
    import numpy as np
    from types import SimpleNamespace
    class Unc:                                  # for_observation's "external" branch, which reads only these attributes
        def for_observation(self, o):
            import pose_uncertainty as pu
            return pu.PoseUncertainty.for_observation(self, o)
    C = np.array([[0.30, 0.02, 0.01], [0.02, 0.20, 0.00], [0.01, 0.00, 0.10]])
    o = SimpleNamespace(range_trusted=True, normal_body_xyz=np.array([1.0, 0.0, 0.0]), external_pose_cov=(C, 0.17))
    got = V.cov_columns(Unc(), o)
    want = dict(cov_xx=0.30, cov_xy=0.02, cov_xz=0.01, cov_yy=0.20, cov_yz=0.0, cov_zz=0.10, cov_normal_sigma=0.17)
    assert got == want, got
    assert all(math.isnan(v) for v in V.cov_columns(None, o).values())
    # det-closemodes: the amodal position fix carries no normal (DET_NET_AUX_PUBLISH_NORMAL false) -- its own covariance still
    # goes into the columns (no normal sigma); a bearing, or a fix without one, stays nan
    o2 = SimpleNamespace(range_trusted=True, normal_body_xyz=None, external_pose_cov=(C, 0.17))
    got2 = V.cov_columns(Unc(), o2)
    assert {k: v for k, v in got2.items() if k != "cov_normal_sigma"} == {k: v for k, v in want.items() if k != "cov_normal_sigma"}, got2
    assert math.isnan(got2["cov_normal_sigma"])
    for o3 in (SimpleNamespace(range_trusted=False, normal_body_xyz=None, external_pose_cov=(C, 0.17)),
               SimpleNamespace(range_trusted=True, normal_body_xyz=None, external_pose_cov=None)):
        assert all(math.isnan(v) for v in V.cov_columns(SimpleNamespace(for_observation=lambda o: None), o3).values())


def test_restamp_takes_the_ingest_timeline(tmp_path=None):
    """`restamp`: t_cap_s = ingest t_s(frame_id) + the output's cam_dt; camera_frame = the record at
    t_s; frame_id and every other cell unchanged. The synthetic file lost its first 7 frames
    (the count from first_frame 2 is 7 frames early, as 0112's was 196)."""
    import json
    import tempfile
    pa = V._pyarrow()
    d = tmp_path or tempfile.mkdtemp()
    d = str(d)
    run = os.path.join(d, "run")
    os.makedirs(os.path.join(run, "csv"))
    with open(os.path.join(run, "csv", "camera_frame.csv"), "w") as fh:
        fh.write("timestamp_ns,t_mono_s,frame\n")
        for cf in range(40):
            fh.write("%d,%r,%d\n" % (int((100.0 + cf / 30.0) * 1e9), 100.0 + cf / 30.0, cf))
    ff, lost = 2, 7
    k = list(range(10))
    t_count = [int((100.0 + (i + ff) / 30.0) * 1e9) / 1e9 + 0.02 for i in k]          # the old, wrong
    t_true = [int((100.0 + (i + ff + lost) / 30.0) * 1e9) / 1e9 for i in k]
    pa.parquet.write_table(pa.table({"frame_id": k, "t_s": t_true}), os.path.join(d, "idx.parquet"))
    base = os.path.join(d, "S")
    pa.parquet.write_table(pa.table({"frame_id": k, "camera_frame": [i + ff for i in k], "t_cap_s": t_count,
                                     "method": ["m%d" % i for i in k]}), base + ".parquet")
    pa.parquet.write_table(pa.table({"frame_id": k, "camera_frame": [i + ff for i in k], "t_cap_s": t_count}),
                           base + ".frames.parquet")
    with open(base + ".json", "w") as fh:
        json.dump({"session_id": "S", "cam_dt_ms": 20.0, "first_frame": ff}, fh)
    assert V.restamp_main([base + ".parquet", run, "--index", os.path.join(d, "idx.parquet")]) == 0
    t = pa.parquet.read_table(base + ".parquet").to_pydict()
    assert t["frame_id"] == k and t["method"] == ["m%d" % i for i in k]
    assert t["camera_frame"] == [i + ff + lost for i in k], t["camera_frame"]
    err = max(abs(a - (b + 0.02)) for a, b in zip(t["t_cap_s"], t_true))
    assert err < 1e-9, "t_cap_s = t_s + 20 ms; max error %g" % err
    shift = t["t_cap_s"][0] - t_count[0]
    assert abs(shift - lost / 30.0) < 1e-6, "moved by 7 frames (0.2333 s), moved %.4f" % shift
    with open(base + ".json") as fh:
        assert json.load(fh)["timeline"] == "ingest"


def test_parity_prefix():
    why = _skip_reason()
    if why:
        if "pytest" in sys.modules:
            import pytest
            pytest.skip(why)
        print(f"SKIP parity: {why}")
        return
    c = parity(PREFIX_FRAMES)
    got = {k: c[k] for k in PREFIX}
    assert c["processed"] == PREFIX_FRAMES, c
    assert got == PREFIX, f"first {PREFIX_FRAMES} fed frames: expected {PREFIX}, got {got} (all: {c})"


def full():
    why = _skip_reason()
    if why:
        print(f"SKIP parity: {why}")
        return 0
    c = parity()
    print("full parity:", c)
    got = {k: c[k] for k in FULL}
    if got != FULL:
        print(f"FAIL: expected {FULL}, got {got}")
        return 1
    print(f"PASS: {c['exact']} of {c['mapgate']} baseline mapgate rows identical, {c['unmatched']} extra, "
          f"{c['not_offered']} published sightings on fed frames the fusion never logged")
    return 0


if __name__ == "__main__":
    for t in (test_to_1920, test_slot_set, test_src_of, test_calibration_by_run_number, test_cov_columns_carry_external_pose_cov):
        t()
        print(f"PASS {t.__name__}")
    if "--full" in sys.argv:
        sys.exit(full())
    test_parity_prefix()
    print("PASS test_parity_prefix")
