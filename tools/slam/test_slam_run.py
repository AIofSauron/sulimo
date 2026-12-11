"""slam_run.py: the solve gate_slam.py runs, with everything it did logged; score_plots.py, which draws a logged folder's score; and
trace_solve.py, which steps through the same solve. Flight 0185's baseline (in the repository)."""
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import slam_run  # noqa: E402

FILES = ["summary.json", "solve.log", "map.json", "score.json", "README.txt",
         "input/imu.csv.gz", "input/attitude.csv.gz", "input/altitude.csv.gz", "input/sightings.csv.gz", "input/notes.json",
         "frontend/stages.csv", "frontend/frontend_track.csv.gz", "frontend/frontend_landmarks.csv",
         "solution/keyframes.csv.gz", "solution/gates.csv", "solution/sightings_solved.csv.gz", "solution/residual_blocks.csv",
         "solution/accel_bias.csv", "solution/yaw_rate_and_baro.csv", "solution/nuisances.json", "solution/covariance.npz",
         "solution/score_table.csv", "plots/overview.png", "plots/residuals.png", "plots/gates.png", "plots/nuisances.png"]


@pytest.fixture(scope="module")
def logged(tmp_path_factory):
    out = tmp_path_factory.mktemp("slam_run") / "b0185"
    rc = slam_run.main([f"baseline:{REPO / 'regression' / 'baseline' / 'gollum_0185'}", "--out", str(out), "--no-map-page"])
    assert rc == 0
    return out, json.loads((out / "summary.json").read_text(encoding="utf-8"))


def test_every_file_is_written(logged):
    out, _ = logged
    missing = [f for f in FILES if not (out / f).is_file()]
    assert not missing, missing


def test_the_numbers_are_gate_slams(logged):
    """Logging changes nothing: 0185's map scores as gate_slam.py scores it (0.099 m, 11 of 11, no stand heights given; 9t and 9b one
    frame, the default since 2026-12-06: 0.111 m solved apart)."""
    _, s = logged
    assert s["warnings"] == []
    assert s["score"]["landmarks"] == 11 == s["score"]["reference_gates"]
    assert s["score"]["plan_rms_m"] == pytest.approx(0.099, abs=0.002)


def test_the_residual_blocks_cover_every_row(logged):
    out, s = logged
    rb = pd.read_csv(out / "solution" / "residual_blocks.csv")
    assert rb.rows.sum() == s["residual_rows"]
    assert rb.cost.sum() == pytest.approx(s["cost"], rel=1e-9)
    assert {"imu_velocity", "baro", "sightings", "normals"} <= set(rb.block)


def test_each_sighting_is_accounted_for(logged):
    out, s = logged
    loaded = pd.read_csv(out / "input" / "sightings.csv.gz")
    solved = pd.read_csv(out / "solution" / "sightings_solved.csv.gz")
    assert (loaded.excluded_by.fillna("") == "").sum() == len(solved) == s["sightings"]["usable"]
    assert solved.in_solve.sum() == s["sightings"]["in_solve"]
    ins = solved[solved.in_solve]
    assert ins.white_norm.notna().all() and ins.res_m.notna().all()
    assert np.all((ins.huber_weight > 0) & (ins.huber_weight <= 1))
    assert (solved.loc[~solved.in_solve, "white_norm"].isna()).all()
    # the logged world point of a sighting sits near the gate it was given
    gates = pd.read_csv(out / "solution" / "gates.csv").set_index("landmark")
    d = np.hypot(ins.world_n.values - gates.loc[ins.landmark.astype(int), "n"].values,
                 ins.world_e.values - gates.loc[ins.landmark.astype(int), "e"].values)
    assert np.median(d) < 0.3


def test_the_stages_are_traced(logged):
    out, _ = logged
    st = pd.read_csv(out / "frontend" / "stages.csv")
    assert list(st.stage) == ["front end", "pass 1", "re-associate 1", "pass 2", "re-associate 2", "pass 3"]
    assert st.loc[st.stage == "pass 3", "landmarks"].item() == 11


def test_score_plots_draw_the_score(logged, tmp_path):
    """score_plots.py fits the map as gate_slam.score fits it (the same plan and heading rms as score.json) and draws both plots."""
    import score_plots
    out, s = logged
    assert score_plots.main([str(out), "--out", str(tmp_path)]) == 0
    for f in ("plan_error.png", "heading_error.png"):
        assert (tmp_path / f).stat().st_size > 10_000, f
    d = score_plots.load(out)
    assert d["rms"] == pytest.approx(s["score"]["plan_rms_m"], abs=1e-9)
    assert math.sqrt(float((d["e_yaw"] ** 2).mean())) == pytest.approx(s["score"]["yaw_rms_deg"], abs=1e-6)
    assert sorted(d["order"]) == sorted(d["names"]) and len(d["names"]) == 11


def test_score_plots_refuse_a_folder_with_no_score(logged, tmp_path):
    """A folder solved with no reference has no score table: score_plots.py says so instead of drawing."""
    import score_plots
    out, _ = logged
    bare = tmp_path / "bare"
    shutil.copytree(out, bare, ignore=shutil.ignore_patterns("score_table.csv", "*.png", "*.gz", "covariance.npz"))
    with pytest.raises(SystemExit, match="no score table"):
        score_plots.load(bare)


def test_trace_solve_agrees_with_run(capsys):
    """trace_solve.py steps through gate_slam.run's stages itself; its front end must count what run()'s own trace counts (exit 0)."""
    import trace_solve
    rc = trace_solve.main([f"baseline:{REPO / 'regression' / 'baseline' / 'gollum_0185'}", "--reference", "none"])
    text = capsys.readouterr().out
    assert rc == 0
    assert "agrees with run()'s: yes" in text
    assert "merged: front-end landmarks" in text and "final: 11 gates" in text
