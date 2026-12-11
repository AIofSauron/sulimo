"""The course map on courses that are not PQ1: the test tracks (tracks.py), the synthetic walk on them (synthetic_walk.py --track), the
score on a course that looks the same turned round, and one track solved end to end."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gate_slam as gs                                # noqa: E402
import synthetic_walk as sw                           # noqa: E402
import tracks as T                                    # noqa: E402


@pytest.mark.parametrize("spec", T.STUDY)
def test_every_track_is_a_course_the_solver_assumes(spec):
    err, warn = T.check(T.course_map(spec))
    assert not err, err
    assert not warn, warn


def test_pq1_reads_as_it_always_did():
    g = sw.course()
    assert [n for n, _, _ in g] == ["1", "2", "3", "4", "5", "6", "7", "8", "9t", "9b", "10"]
    assert T.stacked_on(g) == {"9t"}
    m = json.loads(T.PQ1.read_text())
    lap0 = [x for x in m["gates"] if x["lap"] == 0]
    assert all(np.allclose(c, x["opening_centre_ned"]) for (_, c, _), x in zip(g, lap0))


def test_a_track_is_a_course_map_gate_slam_scores_by_name(tmp_path):
    f = tmp_path / "oval.json"
    f.write_text(json.dumps(T.course_map("oval")))
    ref, _ = gs.load_reference(f)
    assert list(ref) == [f"O{i}" for i in range(1, 9)]
    assert T.course_map("random:2") == T.course_map("random:2")          # seeded: the same course every time


def test_a_frame_hides_what_is_behind_it_and_its_opening_does_not():
    gc = np.array([[5.0, 0.0, -1.394], [10.0, 0.0, -1.394]])             # two gates in line, north of the camera, facing it
    gn = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    gr = np.cross(np.array([0.0, 0.0, -1.0]), gn)
    cam = np.array([0.0, 0.0, -1.394])
    through = np.array([[10.0, 0.0, -1.394]])                            # the far gate's centre, seen through the near one's opening
    behind_bar = np.array([[10.0, 2.1, -1.394]])                         # straight behind the near frame's side bar (1.05 m off at 5 m)
    beside = np.array([[10.0, 3.5, -1.394]])                             # clear of the near frame
    assert not sw.hidden_by_frames(cam, through, 1, gc, gn, gr)[0]
    assert sw.hidden_by_frames(cam, behind_bar, 1, gc, gn, gr)[0]
    assert not sw.hidden_by_frames(cam, beside, 1, gc, gn, gr)[0]
    assert not sw.hidden_by_frames(cam, np.array([[5.0, 1.0, -1.394]]), 0, gc, gn, gr)[0]   # a gate does not hide itself


@pytest.mark.parametrize("pattern", ["gates", "open", "full"])
@pytest.mark.parametrize("spec", T.STUDY)
def test_the_walk_goes_through_only_the_gates_it_means_to(spec, pattern):
    """gates and full: through each gate within reach once, the way it is raced; open: through none. No leg between gates goes
    through a frame (gate_slam.axis_directions would read it as a crossing)."""
    _, p, _, _, _ = sw.person_walk(0, 0.005, pattern, track=spec)
    g = sw.course(spec)
    on_top = T.stacked_on(g)
    for name, c, _ in g:
        crossed = sw.crossings(p, [(name, c, _)])[name]
        meant = pattern != "open" and name not in on_top and -c[2] <= sw.REACH_M
        assert crossed == ([1] if meant else []), (spec, pattern, name, crossed)
    assert p[0, 2] == pytest.approx(-0.085)


def test_a_course_that_looks_the_same_turned_round_is_not_scored_turned_round(tmp_path):
    """The oval is the same turned 180 deg about its middle: both fits are as good. The one that does not turn the map is taken."""
    m = T.course_map("oval")
    ref = T.openings(m)
    rng = np.random.default_rng(0)
    gates = np.array([c for _, c, _ in ref]) + rng.normal(0, 0.01, (len(ref), 3))
    yaws = np.array([math.atan2(a[1], a[0]) for _, _, a in ref])
    p = SimpleNamespace(gates=gates, gate_yaws=yaws, G=len(ref), label=np.zeros(0, int), poses=(np.zeros((3, 3)), None, None))
    f = tmp_path / "oval.json"
    f.write_text(json.dumps(m))
    sc = gs.score(p, f)
    assert list(sc["table"].gate) == [n for n, _, _ in ref]
    assert abs(sc["rot_deg"]) < 1.0 and sc["rms_plan"] < 0.03


def test_a_slow_first_turn_is_not_taken_for_the_gyros_bias():
    """12 s still on the pad, then a turn of 47 deg eased in over 14.5 s, as a walk's first long leg starts (figure8). The coarse test
    (5 deg/s, 1 m/s^2) finds it seconds late; first_motion finds it within a second, so the bias averaged before it is the bias."""
    rng = np.random.default_rng(1)
    dt = 0.005
    t = 1000.0 + np.arange(int(40 / dt)) * dt
    bias = np.radians([0.2, -0.15, 0.3])
    u = np.clip((t - 1012.0) / 14.5, 0.0, 1.0)
    rate = math.radians(47.0) * 30 * u ** 2 * (1 - u) ** 2 / 14.5          # d/dt of a minimum-jerk ease
    w_b = np.c_[np.zeros_like(t), np.zeros_like(t), rate] + bias + rng.normal(0, math.radians(0.15), (len(t), 3))
    f_b = np.array([0.0, 0.0, -gs.G]) + rng.normal(0, 0.08, (len(t), 3))
    coarse = float(t[np.argmax(np.degrees(np.abs(w_b[:, 2])) > 5.0)])
    fine = gs.first_motion(t, f_b, w_b, coarse)
    assert coarse - 1012.0 > 2.0                                          # the coarse moment is late
    assert 1011.7 < fine < 1013.0
    est = w_b[t < fine - 1.0].mean(axis=0)
    assert np.degrees(np.abs(est - bias)).max() < 0.02
    still = np.c_[np.zeros_like(t), np.zeros_like(t), np.zeros_like(t)] + bias + rng.normal(0, math.radians(0.15), (len(t), 3))
    assert gs.first_motion(t, f_b, still, t[-1]) == t[-1]               # a pad that never moves never moves


@pytest.fixture(scope="module")
def stacks_walk(tmp_path_factory):
    """The stacks track walked through each gate, frames hiding what is behind them: two double stacks, a gate 2.6 m up, a double-wide
    pair, and a start that sees no gate."""
    d = tmp_path_factory.mktemp("stacks")
    truth = sw.write_walk(d, seed=3, pattern="gates", track="stacks", occlusion=True)
    fl = gs.load_walk(d)
    return fl, gs.run(fl, gs.walk_cfg()), truth, d / "track.json"


def test_a_course_with_stacks_and_a_pair_is_mapped_against_its_truth(stacks_walk):
    fl, p, truth, ref = stacks_walk
    w = truth["walk"]
    assert w["frames_with_a_corner_hidden"] > 0
    names = [g["name"] for g in w["gates"]]
    true = np.array([g["opening_centre_ned"] for g in w["gates"]])
    pad = np.array([np.interp(p.t[0], truth["t"], truth["p"][:, i]) for i in range(3)])
    world = p.gates + pad                     # the map's frame is the first keyframe, the pad, nose north: nothing fitted
    from scipy.optimize import linear_sum_assignment
    dist = np.linalg.norm(world[:, None, :] - true[None, :, :], axis=2)
    ia, ib = linear_sum_assignment(dist)
    found = dist[ia, ib] < 1.0
    print(f"\nstacks: {p.G} landmarks for {len(names)} openings; no fit: plan errors (cm) "
          + ", ".join(f"{names[j]} {100 * np.hypot(*(world[i] - true[j])[:2]):.1f}" for i, j in zip(ia, ib)))
    assert p.G == len(names) and found.all()
    sc = gs.score(p, ref)
    assert sc["rms_plan"] < 0.05                                          # the map as a shape
    assert float(np.sqrt(np.mean(np.sum((world[ia] - true[ib])[:, :2] ** 2, axis=1)))) < 0.25   # and where it is against the pad
    assert float(np.sqrt(np.mean((world[ia] - true[ib])[:, 2] ** 2))) < 0.06                    # heights, above the start


def test_a_walk_whose_start_sees_no_gate_starts_its_map_on_the_pad(stacks_walk):
    """The first sighting comes once the drone is carried: the first keyframe is still on the pad, standing, at zero velocity."""
    fl, p, _, _ = stacks_walk
    first_sighting = float(fl.sightings.t.min())
    assert p.t[0] == pytest.approx(fl.still[0, 0])
    assert p.t[0] < first_sighting - 5.0
    _, v, _ = p.poses
    assert np.abs(v[p.t < fl.still[0, 1]]).max() < 0.02
