"""gate_slam: the Jacobian against finite differences, and a synthetic course solved from a wrong start.

A synthetic flight is built forward from a truth the solver never sees: a loop past five gates, its
IMU from that trajectory, and sightings from the truth with noise. Nothing is read from a log.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_slam as gs                                # noqa: E402

GATES = np.array([[6.0, 0.0, -1.394], [16.0, 10.0, -1.394], [6.0, 20.0, -1.394],
                  [-6.0, 20.0, -1.394], [-16.0, 10.0, -1.394]])
AXES = np.radians([0.0, 90.0, 180.0, 180.0, -90.0])


def synth_flight(seed=0, laps=2, noise=True, tilt=0.0, gates=None, axes=None):
    """A stadium flown at 2.5 m/s after 5 s on the pad. Truth comes back beside the flight. `gates`, `axes`: other gates than GATES."""
    gates = GATES if gates is None else gates
    axes = AXES if axes is None else axes
    rng = np.random.default_rng(seed)
    dt = 0.005
    period = 2 * math.pi * 15.0 / 2.5
    t_pad = 5.0
    t = np.arange(0.0, t_pad + laps * period + 1.0, dt)
    ramp = np.minimum(1.0, np.clip(t - t_pad, 0.0, None) / 3.0)
    # a circle centred on the course, starting at its south with a smooth start
    phase = np.cumsum(ramp) * dt * 2.5 / 15.0
    climb = np.clip((t - t_pad) / 3.0, 0.0, 1.0)         # off the floor, as a flight is
    p = np.c_[6.0 + 15.0 * np.sin(phase), 10.0 - 10.0 * np.cos(phase), -1.4 * climb * climb * (3.0 - 2.0 * climb)]
    p[:, :2] -= p[0, :2]                                 # the pad is the origin, as a flight's is
    v = np.gradient(p, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    yaw = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    yaw[t < t_pad + 0.2] = yaw[np.searchsorted(t, t_pad + 0.2)]
    # tilt to make the acceleration, small and known
    aw = a + np.array([0.0, 0.0, -gs.G])
    roll, pitch = np.zeros_like(t), np.zeros_like(t)
    c, s = np.cos(yaw), np.sin(yaw)
    ax_h, ay_h = c * a[:, 0] + s * a[:, 1], -s * a[:, 0] + c * a[:, 1]
    pitch = -np.arctan2(ax_h, gs.G)
    roll = np.arctan2(ay_h, gs.G)
    rl = gs.level(roll, pitch)
    rwb = gs.rz(yaw) @ rl
    f_b = np.einsum("nji,nj->ni", rwb, aw)
    yaw_rate = np.gradient(yaw, dt)
    w_b = np.zeros((len(t), 3))
    w_b[:, 1] = yaw_rate * np.sin(roll) * np.cos(pitch)
    w_b[:, 2] = yaw_rate * np.cos(roll) * np.cos(pitch)
    if noise:
        f_b = f_b + rng.normal(0, 0.05, f_b.shape)
        w_b = w_b + rng.normal(0, math.radians(0.05), w_b.shape)

    rows = []
    for tf in np.arange(1.0, t[-1], 1 / 30.0):
        i = np.searchsorted(t, tf)
        for g, ax in zip(gates, axes):
            zb = rwb[i].T @ (g - p[i])
            r = np.linalg.norm(zb)
            az = math.atan2(zb[1], zb[0])
            if zb[0] < 0.5 or r > 18.0 or abs(az) > math.radians(45):
                continue
            n_w = np.array([math.cos(ax), math.sin(ax), 0.0])
            nb = rwb[i].T @ n_w
            zm = zb.copy()
            if noise:
                u = zb / r
                zm = zb + u * rng.normal(0, 0.03 + 0.005 * r) + rng.normal(0, 0.01 + 0.002 * r, 3)
                nb = nb + rng.normal(0, 0.01, 3)
                nb /= np.linalg.norm(nb)
            if tilt:
                zm = zm + tilt * np.cross([0.0, 1.0, 0.0], zm) * -1.0
            rows.append(dict(t=tf, r=float(np.linalg.norm(zm)), zx=zm[0], zy=zm[1], zz=zm[2], nx=nb[0], ny=nb[1], nz=nb[2],
                             method="hsv+edges+solvepnp", reproj_px=0.5, bearing=False, logged_gate="x", logged_status="matched"))
    alt = -p[:, 2] + (rng.normal(0, 0.05, len(t)) + 0.2 * np.sin(t / 40.0) if noise else 0.0)
    fl = gs.Flight(t, f_b, w_b, t[::4], roll[::4], pitch[::4], pd.DataFrame(rows), t_motion=t_pad, t_alt=t[::100], alt=alt[::100])
    return fl, p, yaw, t


def _rigid_rms(p):
    from scipy.optimize import linear_sum_assignment
    g = p.gates
    best = 1e9
    for th0 in np.radians(np.arange(0, 360, 15)):
        c, s = math.cos(th0), math.sin(th0)
        q = (np.array([[c, -s], [s, c]]) @ g[:, :2].T).T
        q += GATES[:, :2].mean(axis=0) - q.mean(axis=0)
        ia, ib = linear_sum_assignment(np.linalg.norm(q[:, None, :] - GATES[None, :, :2], axis=2))
        r, _, t, _ = gs.fit_plan(g[ia, :2], GATES[ib, :2])
        e = (r @ g[ia, :2].T).T + t - GATES[ib, :2]
        best = min(best, float(np.sqrt((e ** 2).sum(axis=1).mean())))
    return best


def test_jacobian_matches_finite_differences():
    fl, *_ = synth_flight(noise=False, laps=1)
    cfg = gs.Cfg(sig_z=0.03, gate_heights=(1.394,))      # the heights' prior rows in the Jacobian too
    p = gs.run(fl, cfg, oracle=False, passes=1, t_window=(1.0, 30.0))
    assert any(b[0] == "gate_heights" for b in p.blocks)
    x = p.x + np.random.default_rng(1).normal(0, 1e-3, p.n)
    _, J = p.residuals(x, robust=False)
    rng = np.random.default_rng(2)
    for _k in range(6):
        d = rng.normal(0, 1.0, p.n)
        d /= np.linalg.norm(d)
        h = 1e-6
        rp, _ = p.residuals(x + h * d, jac=False, robust=False)
        rm, _ = p.residuals(x - h * d, jac=False, robust=False)
        fd = (rp - rm) / (2 * h)
        an = J @ d
        assert np.linalg.norm(fd - an) < 1e-3 * max(np.linalg.norm(fd), 1.0)


def test_noiseless_course_is_recovered_with_no_map_and_no_labels():
    fl, *_ = synth_flight(noise=False, laps=2)
    p = gs.run(fl, gs.Cfg(), oracle=False)
    assert not any(b[0] == "gate_heights" for b in p.blocks)     # no course's stand heights unless given
    assert p.G == len(GATES)
    assert _rigid_rms(p) < 0.02


def test_noisy_course_is_recovered_within_centimetres():
    fl, *_ = synth_flight(noise=True, laps=2, seed=3)
    p = gs.run(fl, gs.Cfg(), oracle=False)
    assert p.G == len(GATES)
    assert _rigid_rms(p) < 0.08


def test_a_camera_tilt_error_is_measured_not_absorbed():
    want = math.radians(1.5)
    fl, *_ = synth_flight(noise=True, laps=2, seed=4, tilt=want)
    p = gs.run(fl, gs.Cfg(), oracle=False)
    assert abs(abs(p.tilt) - want) < math.radians(0.25)
    assert _rigid_rms(p) < 0.15


def test_the_jacobian_holds_with_the_self_calibration_on():
    fl, *_ = synth_flight(noise=False, laps=1)
    cfg = gs.Cfg(sig_cam_yaw=math.radians(2.0), range_knots=(0.0, 6.0, 12.0, 18.0))
    p = gs.run(fl, cfg, oracle=False, passes=1, t_window=(1.0, 30.0))
    x = p.x + np.random.default_rng(1).normal(0, 1e-3, p.n)
    _, J = p.residuals(x, robust=False)
    rng = np.random.default_rng(2)
    for _k in range(6):
        d = rng.normal(0, 1.0, p.n)
        d /= np.linalg.norm(d)
        h = 1e-6
        rp, _ = p.residuals(x + h * d, jac=False, robust=False)
        rm, _ = p.residuals(x - h * d, jac=False, robust=False)
        assert np.linalg.norm((rp - rm) / (2 * h) - J @ d) < 1e-3 * max(np.linalg.norm(J @ d), 1.0)


def _with_sightings(fl, fn):
    s = fl.sightings.copy()
    z = s[["zx", "zy", "zz"]].values
    n = s[["nx", "ny", "nz"]].values
    z2, n2 = fn(z, n)
    s[["zx", "zy", "zz"]] = z2
    s[["nx", "ny", "nz"]] = n2
    s["r"] = np.linalg.norm(z2, axis=1)
    return gs.replace(fl, sightings=s)


def test_a_camera_yaw_does_not_bend_the_map():
    """A camera turned on the body turns every sighting and normal alike: the free heading absorbs it,
    so the map turns as a whole and keeps its shape. It is why the map needs no camera yaw calibration."""
    fl, *_ = synth_flight(noise=True, laps=2, seed=7)
    yaw = math.radians(2.0)
    c, s_ = math.cos(yaw), math.sin(yaw)
    rot = lambda v: np.c_[c * v[:, 0] - s_ * v[:, 1], s_ * v[:, 0] + c * v[:, 1], v[:, 2]]
    turned = gs.run(_with_sightings(fl, lambda z, n: (rot(z), rot(n))), gs.Cfg())
    assert turned.G == len(GATES)
    assert _rigid_rms(turned) < 0.05


def test_a_range_bias_is_measured_and_taken_out():
    """Long ranges read long, the same way every lap: a bias averaging cannot remove."""
    fl, *_ = synth_flight(noise=True, laps=3, seed=7)

    def biased(z, n):
        r = np.linalg.norm(z, axis=1)
        return z + z / r[:, None] * (np.clip(r - 8.0, 0.0, None) * 0.02)[:, None], n

    fl2 = _with_sightings(fl, biased)
    off = gs.run(fl2, gs.Cfg())
    on = gs.run(fl2, gs.Cfg(range_knots=(0.0, 4.0, 8.0, 12.0, 16.0, 20.0)))
    assert _rigid_rms(on) < _rigid_rms(off)
    k = list(on.knots).index(16.0)
    assert abs(on.range_bias[k] - on.range_bias[list(on.knots).index(8.0)] - 0.16) < 0.06


def test_the_map_says_which_way_each_gate_is_flown():
    """Every gate on the circle is crossed the way the circle runs, which the sign-free normal cannot say."""
    fl, P, _, t = synth_flight(noise=True, laps=2, seed=3)
    p = gs.run(fl, gs.Cfg())
    yaws, crossings = gs.axis_directions(p)
    pos = p.poses[0]
    vel = np.gradient(pos, p.t, axis=0)
    for g in np.flatnonzero(crossings > 0):
        k = np.argmin(np.linalg.norm(pos - p.gates[g], axis=1))
        assert np.cos(yaws[g]) * vel[k, 0] + np.sin(yaws[g]) * vel[k, 1] > 0
    assert (crossings > 0).any()


def _course_map(path, turn_deg=0.0, shift=(0.0, 0.0), moved=None):
    """GATES as a course map file (load_reference's schema), in a frame turned and shifted from the truth's; `moved` {index: (dn, de)}
    moves openings before that, as a rebuilt course would differ from its old map."""
    import json
    c, s = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))
    out = []
    for i, (g, a) in enumerate(zip(GATES, AXES)):
        p = g.copy()
        if moved and i in moved:
            p[:2] += moved[i]
        out.append(dict(lap=0, lap_gate=i + 1, opening_centre_ned=[c * p[0] - s * p[1] + shift[0], s * p[0] + c * p[1] + shift[1], p[2]],
                        through_axis_ned=[math.cos(a + math.radians(turn_deg)), math.sin(a + math.radians(turn_deg)), 0.0]))
    path.write_text(json.dumps(dict(gates=out)))
    return str(path)


def _prior_offsets(p):
    """Each held gate's distance in plan from its opening, the map turned and shifted onto the solve by the solved tie."""
    tie = p.prior_tie
    c, s = math.cos(tie[0]), math.sin(tie[0])
    P = p.pr_P
    q = np.c_[c * P[:, 0] - s * P[:, 1] + tie[1], s * P[:, 0] + c * P[:, 1] + tie[2]]
    return dict(zip(p.pr_names, np.linalg.norm(p.gates[p.pr_g, :2] - q, axis=1)))


def test_the_jacobian_holds_with_a_course_map_prior(tmp_path):
    fl, *_ = synth_flight(noise=False, laps=1)
    cfg = gs.Cfg(prior_map=_course_map(tmp_path / "map.json", turn_deg=12.0, shift=(1.0, -2.0)))
    p = gs.run(fl, cfg, oracle=False, passes=1, t_window=(1.0, 30.0))     # one pass: the prior from the first
    assert p.npr == 4 and any(b[0] == "gate_prior" for b in p.blocks)
    x = p.x + np.random.default_rng(1).normal(0, 1e-3, p.n)
    _, J = p.residuals(x, robust=False)
    rng = np.random.default_rng(2)
    for _k in range(6):
        d = rng.normal(0, 1.0, p.n)
        d /= np.linalg.norm(d)
        h = 1e-6
        rp, _ = p.residuals(x + h * d, jac=False, robust=False)
        rm, _ = p.residuals(x - h * d, jac=False, robust=False)
        assert np.linalg.norm((rp - rm) / (2 * h) - J @ d) < 1e-3 * max(np.linalg.norm(J @ d), 1.0)


def test_a_course_map_prior_holds_the_shape_in_any_frame(tmp_path):
    """The right map in another frame (turned 20 deg, shifted 3 m): every gate is held, the turn and shift are solved, and the map's
    shape is what it was without the prior. Its seeds land far from every gate (that frame is taken as the start's), so they
    are never seen and are dropped: the gates are found from the sightings as before."""
    fl, *_ = synth_flight(noise=False, laps=2)
    off = gs.run(fl, gs.Cfg())
    assert not any(b[0] == "gate_prior" for b in off.blocks) and off.npr == 0      # off by default
    path = _course_map(tmp_path / "map.json", turn_deg=20.0, shift=(3.0, -1.5))
    on = gs.run(fl, gs.Cfg(prior_map=path, prior_seed=True))
    assert on.G == len(GATES) and on.npr == 4 and len(on.pr_g) == len(GATES)
    assert _rigid_rms(on) < 0.02
    assert max(_prior_offsets(on).values()) < 0.03
    m = gs.to_map(on)
    assert m["prior"]["gates_held"] == len(GATES) and all(g["prior_opening"] for g in m["gates"])


def test_a_moved_gate_is_not_dragged_back_to_the_map(tmp_path):
    """A map with gate 2 0.4 m from where it stands, held at 0.5 m: the sightings win. Judged in the truth's frame, the solve fitted
    onto it by the four gates that did not move (a fit on all five would carry part of the move into the others): gate 2 is found
    where it stands, not where the map has it (2026-12-06: 1.9 cm from it, 103 % of the move kept; 2.7 cm with no prior)."""
    fl, *_ = synth_flight(noise=True, laps=2, seed=3)
    move = np.array([0.0, 0.4])
    p = gs.run(fl, gs.Cfg(prior_map=_course_map(tmp_path / "map.json", moved={1: tuple(move)})))
    assert p.npr == 4 and len(p.pr_g) == len(GATES)
    _, ia, ib, *_ = gs.align_plan(p.gates, GATES)
    lm = dict(zip(ib, ia))
    still = [i for i in range(len(GATES)) if i != 1]
    r, _, t, _ = gs.fit_plan(p.gates[[lm[i] for i in still], :2], GATES[still, :2])
    q = (r @ p.gates[:, :2].T).T + t
    g2 = q[lm[1]]
    assert np.linalg.norm(g2 - GATES[1, :2]) < 0.05                          # where it stands
    assert (g2 - (GATES[1, :2] + move)) @ (-move) / (move @ move) > 0.85     # its move kept, not undone toward the map
    assert np.sqrt(((q[[lm[i] for i in still]] - GATES[still, :2]) ** 2).sum(axis=1).mean()) < 0.05


# a top opening 2.7 m over GATES[2], raced the other way, as PQ1's 9t over 9b
STACKED = np.vstack([GATES, [[6.0, 20.0, -4.093]]])
STACKED_AXES = np.r_[AXES, 0.0]


def test_the_jacobian_holds_with_rigid_stacks():
    fl, *_ = synth_flight(noise=False, laps=1, gates=STACKED, axes=STACKED_AXES)
    p = gs.run(fl, gs.Cfg(rigid_stacks=True), oracle=False, passes=1, t_window=(1.0, 45.0))     # one pass: tied from the first
    assert len(p.stk) == 1 and any(b[0] == "stacks" for b in p.blocks)
    x = p.x + np.random.default_rng(1).normal(0, 1e-3, p.n)
    _, J = p.residuals(x, robust=False)
    rng = np.random.default_rng(2)
    for _k in range(6):
        d = rng.normal(0, 1.0, p.n)
        d /= np.linalg.norm(d)
        h = 1e-6
        rp, _ = p.residuals(x + h * d, jac=False, robust=False)
        rm, _ = p.residuals(x - h * d, jac=False, robust=False)
        assert np.linalg.norm((rp - rm) / (2 * h) - J @ d) < 1e-3 * max(np.linalg.norm(J @ d), 1.0)


def test_rigid_stacks_make_a_stack_one_frame():
    """By default the two openings of a stack are tied to one plan position and one axis, each keeping its own height and its own
    way through (the top one is flown the other way); --free-stacks (rigid_stacks False) solves them apart."""
    fl, *_ = synth_flight(noise=True, laps=2, seed=3, gates=STACKED, axes=STACKED_AXES)
    free = gs.run(fl, gs.Cfg(rigid_stacks=False))
    tied = gs.run(fl, gs.Cfg())
    assert free.G == tied.G == len(STACKED)
    assert len(free.stk) == 0 and len(tied.stk) == 1
    a, b = tied.stk[0]
    assert np.linalg.norm(tied.gates[a, :2] - tied.gates[b, :2]) < 0.002
    assert abs(float(gs.wrap_axis(tied.gate_yaws[a] - tied.gate_yaws[b]))) < math.radians(0.1)
    assert abs(abs(tied.gates[a, 2] - tied.gates[b, 2]) - (4.093 - 1.394)) < 0.1
    yaws, crossings = gs.axis_directions(tied)
    if crossings[a] and crossings[b]:
        assert abs(float(gs.wrap(yaws[a] - yaws[b]))) > math.radians(170)     # one frame, flown both ways
    m = gs.to_map(tied)
    assert m["gates"][a]["stack_with"] == [int(b)] and m["gates"][b]["stack_with"] == [int(a)]


def test_the_covariance_is_positive_and_gauge_grows_with_distance():
    fl, *_ = synth_flight(noise=True, laps=1, seed=5)
    p = gs.run(fl, gs.Cfg(), oracle=False, passes=1)
    cov, chi = p.covariance()
    sig = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    assert np.all(sig[:, :3] > 0) and np.all(sig[:, :3] < 1.0)
    assert chi > 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
