"""Stage 2b of the C++ port: map_fusion.MapFusion in C++ (map_fusion_native.NativeMapFusion,
native/eskf/map_fusion.cpp) against map_fusion.py, the fusion that flew 0185.

    python3 flight_client/test_map_fusion_native.py        (or pytest)

Two twin filters (the stage-2a class, itself held to the flown one by test_eskf15_full.py), one
fused by the Python MapFusion, one by the C++; the same random frames go to both: the PQ1
course map, a drone flying past its gates, sightings ranged and bearing-only, with and without
normals, tilted normals, twins of one gate, frames captured late, stale and before a reset,
filters lost and relocalising, the start pose from gate 1 and a LOST start. After every frame:
every record (every key, floats bit for bit), the frame's result, the counters, the hypothesis
list, the normals written back into the sightings, and the filters' state.

Linux / WSL with native/build.sh eskf (Ubuntu's numpy 1.21.5); skips where it is not built.
"""
import copy
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eskf15  # noqa: E402
import map_fusion  # noqa: E402

try:
    import eskf15_native  # noqa: E402
    FULL = eskf15_native.make_full_class(eskf15, eskf15_native.make_native_class(eskf15))
    import map_fusion_native  # noqa: E402
    SKIP = None
except ImportError as e:
    FULL = None
    SKIP = str(e)
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(f"native module not built: {SKIP}", allow_module_level=True)

CAM = np.array([0.08, 0.0, -0.03])


def same(a, b, path="") -> str:
    """'' when equal (floats bit for bit, types alike), else where they differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            return f"{path}: keys {list(a)} vs {list(b)}"
        for k in a:
            d = same(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return ""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: len {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = same(x, y, f"{path}[{i}]")
            if d:
                return d
        return ""
    if isinstance(a, set) and isinstance(b, set):
        return "" if a == b else f"{path}: {a} vs {b}"
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a, float), np.asarray(b, float)
        ok = a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))
        return "" if ok else f"{path}: {a} vs {b}"
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return "" if (a is b or (type(a) is type(b) and a == b)) else f"{path}: {a!r} vs {b!r}"
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        fa, fb = float(a), float(b)
        return "" if (fa == fb or (fa != fa and fb != fb)) else f"{path}: {fa!r} vs {fb!r}"
    return "" if a == b else f"{path}: {a!r} vs {b!r}"


def filter_diff(x, y):
    for k in ("p", "v", "q", "ab", "wb", "P"):
        if not np.array_equal(getattr(x, k), getattr(y, k)):
            return k
    for k in ("t_us", "n_stale", "_t_reset_us", "armed"):
        if getattr(x, k) != getattr(y, k):
            return k
    return None


def cb_diff(x, y):
    """The two filters' ColoredBias states (eskf15.ColoredBias): on alike and, slot for slot, the same u, X, B, last use and
    kind, bit for bit. The keys are each fusion's own ids (tuples in map_fusion.py, integers in map_fusion.cpp): not compared."""
    a, b = x.cb, y.cb
    if a is None or b is None:
        return "" if a is None and b is None else f"on: {a is not None} vs {b is not None}"
    if (a.tau, a.max_slots, a.drop_tau, a.consider) != (b.tau, b.max_slots, b.drop_tau, b.consider):
        return "settings"
    return (same(a.m, b.m, "m") or same(a.u, b.u, "u") or same(a.X, b.X, "X") or same(a.B, b.B, "B")
            or same([float(t) for t in a.last_us], [float(t) for t in b.last_us], "last_us") or same(a.const, b.const, "const"))


class Pair:
    def __init__(self, rng, gates=None, **kw):
        self.ea, self.eb = FULL(spawn_yaw=0.3), FULL(spawn_yaw=0.3)
        gates = map_fusion.load_map() if gates is None else gates
        self.gates = gates
        self.a = map_fusion.MapFusion(gates, cam_offset=CAM, **kw)
        self.b = map_fusion_native.NativeMapFusion(gates, cam_offset=CAM, **kw)
        self.rng = rng
        self.t_us = 10**8

    def both(self, name, *args, **kw):
        """The same call on the two filters (the flown filter's API)."""
        ra = getattr(self.ea, name)(*args, **kw)
        rb = getattr(self.eb, name)(*args, **kw)
        return ra, rb

    def check(self, what):
        for k in ("n_offered", "n_accepted", "n_bearing", "n_reloc", "n_frames", "t_last_accepted"):
            d = same(getattr(self.a, k), getattr(self.b, k), k)
            assert not d, (what, d)
        d = same(self.a.reloc.hyps, self.b.reloc.hyps, "hyps")
        assert not d, (what, d)
        d = same(self.a.relocs, self.b.relocs, "relocs")
        assert not d, (what, d)
        assert self.a.reloc.heading == self.b.reloc.heading, what
        d = same(sorted((int(k), list(v)) for k, v in self.a.hist.items() if len(v)),     # per gate; the
                 sorted((int(k), list(v)) for k, v in self.b.hist.items() if len(v)), "hist")  # order is not state
        assert not d, (what, d)
        f = filter_diff(self.ea, self.eb)
        assert f is None, (what, "filter", f)
        d = cb_diff(self.ea, self.eb)
        assert not d, (what, "colored bias", d)
        for k in ("n_partial", "n_partial_accepted", "n_lost_exit", "lost_exits"):
            if hasattr(self.a, k):
                d = same(getattr(self.a, k), getattr(self.b, k), k)
                assert not d, (what, d)


def sighting(rng, e, gate, t_cap, frame, det, kind):
    """A detection of `gate` as the filter at `e` would see it, with noise; kind one of
    ranged | bearing | nonormal | tilted | junk."""
    R = e.R
    pos = R.T @ (gate["p"] - e.p) + CAM * 0 + np.array([rng.gauss(0, 0.3) for _ in range(3)])
    n = -(R.T @ gate["axis"]) + np.array([rng.gauss(0, 0.08) for _ in range(3)])
    if rng.random() < 0.5:
        n = -n
    if kind == "tilted":
        n = np.array([0.1, 0.0, 1.0])
    method = rng.choice(["classical", "v2+corners", "v2+corners+mixed", "inner-nf", "hsv+nf-corner-outer"])
    s = map_fusion.Sighting(t_cap, pos, None if kind in ("nonormal", "bearing") else n,
                            range_trusted=kind != "bearing",
                            range_sigma_m=rng.choice([None, None, 0.4, float("nan")]),
                            reproj_px=rng.choice([0.3, 0.8, 1.5, 2.5, float("nan")]),
                            area_px=rng.choice([800.0, 3000.0, 12000.0, 40000.0]) * rng.uniform(0.9, 1.1),
                            method=method, frame=frame, det=det)
    if kind == "junk":
        s.pos_body = np.array([rng.gauss(0, 20) for _ in range(3)])
    return s


def sighting_with_cov(rng, e, gate, t_cap, frame, det, kind):
    """sighting() with a measured covariance on three in four of them: a random positive-definite 3 x 3 of 2-60 cm and a
    normal sigma of 0.2-6 degrees, so the fixed model and the measured one both fuse in the same frames."""
    s = sighting(rng, e, gate, t_cap, frame, det, kind)
    if rng.random() < 0.75:
        A = np.array([[rng.gauss(0, 1) for _ in range(3)] for _ in range(3)]) * rng.uniform(0.02, 0.35)
        s.pos_cov_body = A @ A.T + np.eye(3) * rng.uniform(1e-4, 4e-2)
        s.normal_sigma = math.radians(rng.uniform(0.2, 6.0))
    return s


MIXED_METHODS = ["v2+net+pnp+trusted+outer", "v2+net+corners+mixed", "solvepnp", "stack9+pnp", "v2+amodal+pnp+trusted+outer",
                 "v2+amodal+pnp+own", "v2+amodal+pnp+head", "amodal+gsc+k3", "amodal+gsc+full"]


def sighting_mixed(rng, e, gate, t_cap, frame, det, kind):
    """sighting() with the methods of every point convention (map_fusion.point_of: face and mid-plane), and a third of the
    sightings carrying an explicit Sighting.point."""
    s = sighting(rng, e, gate, t_cap, frame, det, kind)
    s.method = rng.choice(MIXED_METHODS)
    s.point = map_fusion.point_of(map_fusion.Sighting(1.0, [1.0, 0, 0], method=s.method))
    if rng.random() < 0.33:
        s.point = rng.choice(["face", "mid"])
    return s


def run_frames(rng, pair, n_frames=250, maker=None, multi_t=False):
    """multi_t: each sighting of a frame captured at one of three epochs (this frame's, one frame and 0.4 s earlier), so a call
    carries several capture epochs and some rows arrive after a newer epoch was fused ("late")."""
    maker = sighting if maker is None else maker
    gates = pair.gates
    # the pad: the drone at the start box, level; a rest window and the seed
    pair.both("seed_from_rest", np.array([0.0, 0.0, -9.81]), yaw=0.3)
    for k in range(n_frames):
        # fly: IMU for 33 ms
        for _ in range(6):
            pair.t_us += 5500
            a = np.array([rng.gauss(0, 0.5), rng.gauss(0, 0.5), -9.81 + rng.gauss(0, 0.5)])
            w = np.array([rng.gauss(0, 0.05) for _ in range(3)])
            pair.both("predict", a, w, 0.0055, pair.t_us)
        if k == 20:
            pair.both("set_armed", True)
        if k % 60 == 45:                                       # a lost filter: the relocaliser's turn
            pair.both("reanchor", sigma_p=rng.choice([6.0, 20.0]), why="test")
        if k % 83 == 70:
            pair.both("reanchor", p=pair.ea.p + np.array([2.0, -1.0, 0.0]), sigma_p=0.5, why="test")
        lag_us = rng.choice([0, 30000, 90000, 200000, 1500000])
        t_cap = (pair.t_us - lag_us) * 1e-6
        ss = []
        n_s = rng.choice([0, 1, 1, 2, 2, 3, 4])
        seen = rng.sample(gates, min(n_s, len(gates)))
        for j, g in enumerate(seen):
            kind = rng.choice(["ranged"] * 6 + ["bearing", "bearing", "nonormal", "tilted", "junk"])
            tc = t_cap - rng.choice([0.0, 0.0, 0.033, 0.4]) if multi_t else t_cap
            ss.append(maker(rng, pair.ea, g, tc, k, j, kind))
            if rng.random() < 0.15:                            # a twin of the same gate
                ss.append(maker(rng, pair.ea, g, t_cap, k, j + 10, "ranged"))
        level_rp = rng.choice([None, (rng.gauss(0, 0.05), rng.gauss(0, 0.05))])
        sa, sb = copy.deepcopy(ss), copy.deepcopy(ss)
        now = pair.t_us * 1e-6
        ra = pair.a.offer(sa, pair.ea, now, level_rp=level_rp)
        rb = pair.b.offer(sb, pair.eb, now, level_rp=level_rp)
        d = same(ra.records, rb.records, "records")
        assert not d, (k, d)
        assert ra.lost == rb.lost and ra.cap_us == rb.cap_us, (k, ra.lost, rb.lost, ra.cap_us, rb.cap_us)
        d = same(ra.reloc, rb.reloc, "reloc")
        assert not d, (k, d)
        for x, y in zip(sa, sb):                                # the normals (and moved points) written back
            d = same(x.normal_body, y.normal_body, "normal_body") or same(x.pos_body, y.pos_body, "pos_body") \
                or same(x.point, y.point, "point")
            assert not d, (k, d)
        for kk in ("n_late", "t_fused_us"):
            d = same(getattr(pair.a, kk), getattr(pair.b, kk), kk)
            assert not d, (k, d)
        assert pair.a.lost_s(now) == pair.b.lost_s(now) or (math.isinf(pair.a.lost_s(now))
                                                            and math.isinf(pair.b.lost_s(now)))
        pair.check(k)
    return pair


def test_frames():
    stats = {"matched": 0, "bearing": 0, "lost": 0, "ambiguous": 0, "duplicate": 0, "stale": 0, "no_match": 0,
             "reloc": 0, "near_field": 0}
    for seed in range(30):
        rng = random.Random(seed)
        kw = rng.choice([{}, dict(snap=False), dict(tau_c=0.0), dict(normal_max_range_m=6.0, sigma_p0=0.5),
                         dict(joint=False), dict(bearing_only=False, lost_sigma_m=2.0),
                         dict(near_field_m=50.0, tau_c=0.0), dict(near_field_m=4.0)])
        p = Pair(rng, **kw)
        orig = p.a.offer

        def offer(ss, e, t, level_rp=None, _o=orig):
            r = _o(ss, e, t, level_rp=level_rp)
            for rec in r.records:
                if rec["status"] in stats:
                    stats[rec["status"]] += 1
            stats["reloc"] += int(r.reloc is not None)
            return r
        p.a.offer = offer
        run_frames(rng, p)
    # the sessions reach every branch that matters
    assert all(v > 0 for k, v in stats.items() if k != "no_match"), stats
    print("  statuses over the sessions:", stats)


def test_one_opening_frames():
    """A map of ONE opening (the cage course, cage_gate_7m10, 2026-12-08): no runner-up to score a sighting against. Both fusions
    bit for bit, every frame. nis2 is NaN on every row, and with the joint assignment off (the only other way to `ambiguous`: two
    rows of the frame for the one gate) no row is ambiguous. Before the fix map_fusion.py raised IndexError on order[1] and
    map_fusion.cpp read past the end of `order` and indexed the scores with what it found there (Gimli 0040_auto: four rows
    "ambiguous" on the one gate, then estimator_node SIGSEGV 30 ms after the first fix)."""
    one = map_fusion.load_map()[:1]
    n_matched = 0
    for seed, kw in enumerate([{}, dict(snap=False), dict(snap=False, lost_exit_frames=3), dict(joint=False),
                               dict(joint=False, tau_c=0.0), dict(near_field_m=4.0)]):
        rng = random.Random(3000 + seed)
        p = Pair(rng, gates=one, **kw)
        orig = p.a.offer

        def offer(ss, e, t, level_rp=None, _o=orig, _joint=kw.get("joint", True)):
            nonlocal n_matched
            r = _o(ss, e, t, level_rp=level_rp)
            for rec in r.records:
                assert math.isnan(rec["nis2"]), ("a runner-up score on a one-opening map", rec)
                assert _joint or rec["status"] != "ambiguous", ("ambiguous with no rival", rec)
                n_matched += rec["status"] == "matched"
            return r
        p.a.offer = offer
        run_frames(rng, p)
    assert n_matched > 0, "the sessions must match the one gate"
    print(f"  one opening: {n_matched} rows matched")


def test_lost_exit_frames():
    """The lost exit (lost_exit_frames, map_fusion.py _lost_exit) in both fusions, bit for bit, over sessions whose filters go
    lost (run_frames' reanchors to sigma 6 / 20 m past lost_sigma_m 3.5): with and without the snap, a looser margin, the
    partial rows beside it. The sessions must take the exit, and also abstain."""
    n_exit = n_lost = 0
    for seed in range(12):
        rng = random.Random(1000 + seed)
        kw = rng.choice([dict(snap=False, lost_exit_frames=2), dict(lost_exit_frames=1, lost_exit_margin=4.0),
                         dict(snap=False, lost_exit_frames=3, lost_exit_margin=8.0, tau_c=0.0)])
        p = Pair(rng, **kw)
        orig = p.a.offer

        def offer(ss, e, t, level_rp=None, _o=orig):
            nonlocal n_lost
            r = _o(ss, e, t, level_rp=level_rp)
            n_lost += int(r.lost)
            return r
        p.a.offer = offer
        run_frames(rng, p)
        n_exit += p.a.n_lost_exit
    for seed in range(4):
        rng = random.Random(2000 + seed)
        kw = dict(GPN, snap=False, lost_exit_frames=2)
        p = Pair(rng, noise=gpn_noise(), **kw)
        run_frames(rng, p, maker=sighting_partial, n_frames=150)
        n_exit += p.a.n_lost_exit
    assert n_exit > 0 and n_lost > 0, (n_exit, n_lost)
    print(f"  lost exits over the sessions: {n_exit}; lost frames left lost: {n_lost}")


def test_pose_cov_frames():
    """Noise(pose_cov=True): the measured covariance in V and the measured normal sigma, Python against C++, bit for bit, over
    sessions in which three in four sightings carry one (map_fusion.Sighting.pos_cov_body / normal_sigma)."""
    used = 0
    for seed in range(12):
        rng = random.Random(500 + seed)
        nz = map_fusion.Noise(pose_cov=True, cov_scale=rng.choice([1.0, 2.5]), cov_floor_m=rng.choice([0.0, 0.05]),
                              cov_map_sigma=rng.choice([0.1, 0.3]), cov_normal_floor_deg=rng.choice([0.0, 0.5]))
        p = Pair(rng, noise=nz, **rng.choice([{}, dict(normal_max_range_m=6.0), dict(tau_c=0.0)]))
        run_frames(rng, p, n_frames=150, maker=sighting_with_cov)
        used += p.a.n_accepted
    assert used > 100, used
    print("  accepted fixes over the pose_cov sessions:", used)


def test_pose_cov_off_ignores_the_covariance():
    """Sightings that carry a covariance, fused with Noise.pose_cov off, ignore it and every cov_* setting: the filters end bit
    for bit where the default Noise leaves them (the default-off promise), on the Python and on the C++ fusion (run_frames
    holds the two together frame by frame)."""
    rng = random.Random(77)
    p1, p2 = Pair(rng), Pair(random.Random(77), noise=map_fusion.Noise(pose_cov=False, cov_scale=9.0, cov_floor_m=3.0))
    run_frames(random.Random(78), p1, n_frames=60, maker=sighting_with_cov)
    run_frames(random.Random(78), p2, n_frames=60, maker=sighting_with_cov)
    assert filter_diff(p1.ea, p2.ea) is None and filter_diff(p1.eb, p2.eb) is None, (
        "pose_cov=False must ignore the covariance fields and the cov_* settings")


def test_init_and_lost_start():
    for seed in range(20):
        rng = random.Random(100 + seed)
        p = Pair(rng)
        p.both("seed_from_rest", np.array([0.0, 0.0, -9.81]), yaw=0.3)
        g1 = p.gates[p.a.labels.index("1")]
        ss = [sighting(rng, p.ea, g1, 100.0, 1, j, rng.choice(["ranged", "ranged", "bearing", "nonormal"]))
              for j in range(rng.choice([0, 1, 2, 3]))]
        rp = (rng.gauss(0, 0.03), rng.gauss(0, 0.03))
        ia = p.a.init_from_gate(copy.deepcopy(ss), p.ea, "1", *rp)
        ib = p.b.init_from_gate(copy.deepcopy(ss), p.eb, "1", *rp)
        d = same(ia, ib, "init")
        assert not d, (seed, d)
        p.check("init")
        if ia is None:
            p.a.start_lost(p.ea)
            p.b.start_lost(p.eb)
            p.check("start_lost")
        try:
            p.a.init_from_gate(ss, p.ea, "nope", 0.0, 0.0)
            ea = None
        except ValueError as e:
            ea = str(e)
        try:
            p.b.init_from_gate(ss, p.eb, "nope", 0.0, 0.0)
            eb = None
        except ValueError as e:
            eb = str(e)
        assert ea == eb, (ea, eb)


def test_to_mid_plane_bitwise():
    """gsc-integrate: map_fusion.to_mid_plane against map_fusion.cpp's, bit for bit (normals either way, none, non-finite,
    every method), and the depth constant."""
    import _eskf15_native as _n
    assert _n.MF_GATE_DEPTH_HALF_M == map_fusion.GATE_DEPTH_HALF_M
    rng = random.Random(9)
    for i in range(400):
        pos = np.array([rng.gauss(4, 3), rng.gauss(0, 3), rng.gauss(0, 2)])
        n = None if i % 7 == 0 else np.array([rng.gauss(0, 1) for _ in range(3)])
        if i % 29 == 0:
            n = np.array([float("nan"), 0.0, 1.0])
        s = map_fusion.Sighting(1.0, pos, n, method=rng.choice(MIXED_METHODS))
        if rng.random() < 0.2:
            s.point = rng.choice(["face", "mid"])
        assert _n.mf_solves_mid_plane(s.method) == map_fusion.solves_mid_plane(s.method), s.method
        pb, pt = _n.mf_to_mid_plane(s, CAM)
        map_fusion.to_mid_plane(s, CAM)
        assert pt == s.point == "mid" and np.array_equal(pb, s.pos_body), (i, pb, s.pos_body)


def test_retilt():
    """The pad's camera-pitch correction on a whole sighting: the position, the normal, the measured covariance and a partial's
    basis at every rank turn together (the C++ turned only the first two until 2026-12-07), and the partial's R does not."""
    import _eskf15_native as _n
    rng = np.random.default_rng(3)
    for i in range(200):
        k = i % 4
        U = np.linalg.qr(rng.normal(size=(3, 3)))[0][:, :k] if i % 8 else np.eye(3)[:, :k]
        A, B = rng.normal(size=(3, 3)), rng.normal(size=(k, k))
        part = map_fusion.Partial(U, B @ B.T + np.eye(k), False, None) if k else None
        s = map_fusion.Sighting(1.0, rng.normal(size=3) * 4.0, None if i % 5 == 0 else rng.normal(size=3), method="gsc",
                                pos_cov_body=None if i % 3 == 0 else A @ A.T, partial=part)
        d = float(rng.normal() * 0.1)
        R_before = None if part is None else part.R.copy()
        got = _n.mf_retilt_sighting(s, d, CAM)
        map_fusion.retilt_sighting(s, d, CAM)
        want = (s.pos_body, s.normal_body, s.pos_cov_body, *((s.partial.U, s.partial.R) if k else (None, None)))
        for name, g, w in zip(("pos", "normal", "cov", "U", "R"), got, want):
            assert (g is None) == (w is None) and (g is None or np.allclose(g, w, rtol=0.0, atol=1e-12)), (i, name, g, w)
        assert not k or np.array_equal(s.partial.R, R_before)


def test_point_mid_frames():
    """gsc-integrate: point "mid" sessions, Python against C++, bit for bit (records, filters, the moved points written back)."""
    for seed in range(12):
        rng = random.Random(900 + seed)
        p = Pair(rng, point="mid", **rng.choice([{}, dict(tau_c=0.0), dict(normal_max_range_m=6.0, sigma_p0=0.5)]))
        run_frames(rng, p, n_frames=150, maker=sighting_mixed)


def test_per_row_tcap_frames():
    """gsc-integrate: calls carrying several capture epochs (each fused at its own, oldest first; rows before an epoch already
    fused refused "late"), Python against C++, bit for bit, both point conventions."""
    late = 0
    for seed in range(12):
        rng = random.Random(1300 + seed)
        p = Pair(rng, capture_epochs=True, **rng.choice([{}, dict(point="mid"), dict(tau_c=0.0, point="mid")]))
        run_frames(rng, p, n_frames=150, maker=sighting_mixed, multi_t=True)
        late += p.a.n_late
    assert late > 20, late
    print("  late rows over the multi-epoch sessions:", late)


def test_init_point_mid():
    for seed in range(20):
        rng = random.Random(1700 + seed)
        p = Pair(rng, point="mid")
        p.both("seed_from_rest", np.array([0.0, 0.0, -9.81]), yaw=0.3)
        g1 = p.gates[p.a.labels.index("1")]
        ss = [sighting_mixed(rng, p.ea, g1, 100.0, 1, j, rng.choice(["ranged", "ranged", "bearing", "nonormal"]))
              for j in range(rng.choice([1, 2, 3]))]
        sa, sb = copy.deepcopy(ss), copy.deepcopy(ss)
        rp = (rng.gauss(0, 0.03), rng.gauss(0, 0.03))
        ia = p.a.init_from_gate(sa, p.ea, "1", *rp)
        ib = p.b.init_from_gate(sb, p.eb, "1", *rp)
        d = same(ia, ib, "init")
        assert not d, (seed, d)
        for x, y in zip(sa, sb):
            d = same(x.pos_body, y.pos_body, "pos_body") or same(x.point, y.point, "point")
            assert not d, (seed, d)
        p.check("init")


def test_map_hv_pieces_bitwise():
    """gsc-integrate: Noise.map_hv's pieces against map_fusion.cpp's, bit for bit: map_cov_hv over random rotations, and V with
    the body-frame map term (fixed and pose_cov models, ranged and bearing, with and without a covariance)."""
    import _eskf15_native as _n
    rng = random.Random(21)
    for i in range(300):
        q = np.array([rng.gauss(0, 1) for _ in range(4)])
        q /= np.linalg.norm(q)
        w, x, y, z = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        hv = (rng.uniform(0.01, 0.1), rng.uniform(0.01, 0.1))
        mcb = map_fusion.map_cov_hv(R, hv)
        assert np.array_equal(mcb, _n.mf_map_cov_hv(R, *hv)), i
        nz = map_fusion.Noise(map_hv=hv, pose_cov=bool(i % 2), cov_scale=rng.choice([1.0, 2.5]),
                              t_floor=rng.choice([0.2, 0.011]), bearing_t_floor=rng.choice([None, 0.2]))   # det-closemodes3
        cfg = {k: getattr(nz, k) for k in ("k_r", "r_floor", "k_t", "t_floor", "map_sigma", "bearing_sigma_r", "bearing_t_scale",
                                           "normal_sigma_deg", "fit_sigma", "px_safety", "pose_cov", "cov_scale", "cov_floor_m",
                                           "cov_map_sigma", "cov_normal_floor_deg", "map_hv", "bearing_t_floor")}
        pos = np.array([rng.uniform(1, 12), rng.gauss(0, 2), rng.gauss(0, 1)])
        s = map_fusion.Sighting(1.0, pos, None, range_trusted=rng.random() < 0.7, reproj_px=rng.uniform(0.2, 3), area_px=4e4)
        if i % 3 == 0:
            A = np.array([[rng.gauss(0, 0.1) for _ in range(3)] for _ in range(3)])
            s.pos_cov_body = A @ A.T
        r, u = float(np.linalg.norm(pos)), pos / np.linalg.norm(pos)
        for m in (mcb, None):
            va, vb = nz.V(s, r=r, u=u, map_cov_body=m), _n.mf_noise_V(cfg, s, r, u, m)
            assert np.array_equal(va, vb), (i, m is None, va, vb)
        cfg0 = dict(cfg, map_hv=None)                               # without map_hv the map term is ignored, as the Python
        assert np.array_equal(map_fusion.Noise(pose_cov=nz.pose_cov, cov_scale=nz.cov_scale, t_floor=nz.t_floor,
                                               bearing_t_floor=nz.bearing_t_floor).V(s, r=r, u=u),
                              _n.mf_noise_V(cfg0, s, r, u, mcb)), i


def test_map_sqrt_hv_bitwise():
    """gsc-corrsig: map_sqrt_hv (the body-frame map of a unit world map error, MapFusion partial_corr_map="bias") against
    map_fusion.cpp's, bit for bit over random rotations; and it is a square root of map_cov_hv"""
    import _eskf15_native as _n
    rng = np.random.default_rng(22)
    for i in range(300):
        q = rng.standard_normal(4)
        q /= np.linalg.norm(q)
        R = eskf15.quat_to_rot(q)
        hv = (float(rng.uniform(0.01, 0.1)), float(rng.uniform(0.01, 0.1)))
        S = map_fusion.map_sqrt_hv(R, hv)
        assert np.array_equal(S, _n.mf_map_sqrt_hv(R, *hv)), i
        assert np.allclose(S @ S.T, map_fusion.map_cov_hv(R, hv), atol=1e-17), i


def test_map_hv_frames():
    """gsc-integrate: Noise(map_hv=...) sessions (--gate-map-main-sigma-hv, the flight default since 2026-10-29), Python against
    C++, bit for bit: the fixed and the pose_cov model, both point conventions, multi-epoch calls."""
    used = 0
    for seed in range(12):
        rng = random.Random(2100 + seed)
        pc = seed % 3 == 2
        nz = map_fusion.Noise(map_hv=rng.choice([tuple(map_fusion.MAP_SIGMA_HV_MEASURED), (0.08, 0.03)]), pose_cov=pc)
        p = Pair(rng, noise=nz, capture_epochs=seed % 2 == 1, **rng.choice([{}, dict(point="mid"), dict(tau_c=0.0, point="mid")]))
        run_frames(rng, p, n_frames=150, maker=sighting_with_cov if pc else sighting_mixed, multi_t=seed % 2 == 1)
        used += p.a.n_accepted
    assert used > 100, used
    print("  accepted fixes over the map_hv sessions:", used)


def test_view_corr():
    """view_corr (C++ only): within tau_c an earlier fix of the gate counts by its view's measured correlation (0.7 from
    the same view; a Gaussian over 3.5 deg of the direction from the gate and 0.5 of ln range: map_fusion.cpp view_rho),
    not as one whole fix. The estimate is placed by reanchor before each frame, so each view is exact."""
    gates = map_fusion.load_map()
    g1 = [g for g in gates if g["label"] == "1"][0]
    side = np.cross([0.0, 0.0, 1.0], g1["axis"])

    def burst(view_corr, places):
        e = FULL(spawn_yaw=0.0)
        e.seed_from_rest(np.array([0.0, 0.0, -9.81]), yaw=0.0)
        m = map_fusion_native.NativeMapFusion(gates, cam_offset=CAM, tau_c=1.0, view_corr=view_corr)
        fs = []
        for k, p in enumerate(places):
            t = 30.0 + k / 30.0
            e.reanchor(p=np.asarray(p, float), sigma_p=0.5, why="test")
            rel = e.R.T @ (g1["p"] - e.p)
            if np.linalg.norm(rel - CAM) < 1e-9:            # on the gate's centre: a sighting still needs a range
                rel = np.array([0.3, 0.0, 0.0])
            s = map_fusion.Sighting(t, rel, -(e.R.T @ g1["axis"]), reproj_px=0.8, area_px=3000.0, method="classical",
                                    frame=k, det=0)
            fs.append(m.offer([s], e, t).records[0]["deweight"])
        return fs

    def at(deg, r):
        a = math.radians(deg)
        return g1["p"] - r * (math.cos(a) * g1["axis"] + math.sin(a) * side)

    same_view = [at(0.0, 5.0)] * 20
    off = burst(False, same_view)
    assert off == [float(k) for k in range(1, 21)], ("off: k x V as before", off)
    on = burst(True, same_view)
    assert np.allclose(on, [1.0 + 0.7 * k for k in range(20)], atol=1e-9), ("one view: 1 + 0.7 per earlier fix", on)
    two = burst(True, [at(0.0, 5.0), at(20.0, 5.0)] * 10)
    assert np.allclose(two, [1.0 + 0.7 * (k // 2) for k in range(20)], atol=1e-6), ("20 deg apart: only the same view counts", two)
    near = burst(True, [at(0.0, 5.0), at(0.0, 10.0)])
    va, vb = at(0.0, 5.0) + CAM - g1["p"], at(0.0, 10.0) + CAM - g1["p"]     # the camera's place from the gate (yaw 0)
    th = math.acos(float(va @ vb) / (np.linalg.norm(va) * np.linalg.norm(vb))) / math.radians(3.5)
    lr = math.log(np.linalg.norm(va) / np.linalg.norm(vb)) / 0.5
    want = 1.0 + 0.7 * math.exp(-0.5 * (th * th + lr * lr))
    assert abs(near[1] - want) < 1e-6, ("about twice the range", near, want)
    # the estimated camera exactly on the gate's centre: 0 / 0 was NaN in the fix's covariance (4.8)
    c = g1["p"] - CAM
    assert np.array_equal(c + CAM, g1["p"]), "this place is not exactly the centre: the case tests nothing"
    centre = burst(True, [c, c, at(0.0, 5.0)])
    assert all(math.isfinite(f) for f in centre), ("the camera on the gate's centre", centre)


def test_refuses_the_python_filter():
    m = map_fusion_native.NativeMapFusion(map_fusion.load_map(), cam_offset=CAM)
    try:
        m.offer([map_fusion.Sighting(1.0, [5.0, 0.0, 0.0])], eskf15.ESKF15Py(), 1.0)
    except TypeError:
        return
    raise AssertionError("a Python filter was accepted")




# ============================================================ the partial rows (GPN's fusion) ==
def _orth(rng, k):
    """A random 3 x k matrix of orthonormal columns."""
    A = np.array([[rng.gauss(0, 1) for _ in range(k)] for _ in range(3)])
    Q, _ = np.linalg.qr(A)
    return Q[:, :k]


def _spd(rng, k, lo=0.005, hi=0.15):
    A = np.array([[rng.gauss(0, 1) for _ in range(k)] for _ in range(k)]) * rng.uniform(lo, hi)
    return A @ A.T + np.eye(k) * rng.uniform(1e-5, 1e-3)


GATES = map_fusion.load_map()


def sighting_partial(rng, e, gate, t_cap, frame, det, kind):
    """sighting_with_cov() (main-net methods, three in four with a measured covariance: --gate-map-row-cov's rows), and in
    two of five a GSC-like rank-k PARTIAL row instead (map_fusion.Partial: k 1..3, a random body-frame basis and covariance);
    a partial row of a 9t/9b member is the stack ALIAS (centred between the members) one time in three, and names its member
    (rightly, wrongly, or not at all) otherwise."""
    s = sighting_with_cov(rng, e, gate, t_cap, frame, det, kind)
    s.method = rng.choice(["v2+net+pnp+trusted+outer", "v2+net+pnp+trusted+inner", "v2+net+pnp+trusted+mixed",
                           "v2+amodal+pnp+own", "v3/hsv+solvepnp", "v3/hsv+partial", "classical"])
    s.point = map_fusion.point_of(map_fusion.Sighting(1.0, [1.0, 0, 0], method=s.method))
    if kind in ("bearing", "junk") or rng.random() < 0.6:
        return s
    k = rng.choice([1, 2, 2, 3, 3])
    lab = gate["label"]
    alias, member = False, None
    pos = np.asarray(s.pos_body, float)
    if lab in ("9t", "9b"):
        if rng.random() < 0.33:
            alias = True
            g9t = [g for g in GATES if g["label"] == "9t"][0]
            g9b = [g for g in GATES if g["label"] == "9b"][0]
            pos = e.R.T @ (0.5 * (np.asarray(g9t["p"]) + np.asarray(g9b["p"])) - e.p) + \
                np.array([rng.gauss(0, 0.2) for _ in range(3)])
        else:
            member = rng.choice([None, lab, lab, "9b" if lab == "9t" else "9t"])
    elif rng.random() < 0.1:
        member = rng.choice(["9t", "9b", "nope"])                 # a stack name on another opening (or none of the map's)
    s.pos_body = pos
    s.method = "amodal+gsc+k%d%s" % (k, "+alias" if alias else "")
    s.partial = map_fusion.Partial(_orth(rng, k), _spd(rng, k), alias, member)
    s.point = "mid"
    s.range_sigma_m = float(np.sqrt(s.partial.R[0, 0])) if k == 3 else None
    s.area_px = rng.choice([400.0, 4000.0, 16000.0])
    s.opening_center = True
    s.pos_cov_body = None
    return s


# GPN's fusion as scored (start_sequence's MapFusion arguments for `--gate-map-partial --gate-map-partial-map-sigma 0.055
# --gate-map-alias-consider --gate-map-stack-kind-assoc --gate-map-point mid --gate-map-main-sigma-hv measured
# --gate-map-floors measured --gate-map-row-cov --gate-map-near-field-m 2.0 --gate-map-capture-epochs`, with the defaults those
# switch on: the bias states 0.454 / 0.25, the partial rows' measured map term)
GPN = dict(partial=True, partial_map_sigma=0.055, alias_consider=True, stack_kind_assoc=True, partial_corr_tau_s=0.454,
           partial_corr_eta=0.25, map_sigma_hv=tuple(map_fusion.MAP_SIGMA_HV_MEASURED), point="mid", near_field_m=2.0,
           capture_epochs=True)


def gpn_noise():
    return map_fusion.Noise(map_hv=tuple(map_fusion.MAP_SIGMA_HV_MEASURED), r_floor=map_fusion.FLOORS_MEASURED[0],
                            t_floor=map_fusion.FLOORS_MEASURED[1], bearing_t_floor=0.2, row_cov=True)


def test_eigh_bitwise():
    """numpy.linalg.eigh / eigvalsh against map_fusion.cpp np_eigh (LAPACK dsyevd), bit for bit: the partial rows' Hb and
    the row covariance's across-ray sigma go through them."""
    import _eskf15_native as _n
    rng = random.Random(31)
    for i in range(400):
        k = 1 + i % 3
        A = _spd(rng, k, 0.001, 2.0)
        if i % 5 == 0:
            A = A + np.array([[rng.gauss(0, 1e-9) for _ in range(k)] for _ in range(k)])     # not exactly symmetric
        w, Q = np.linalg.eigh(A)
        w2, Q2 = _n.mf_eigh(A, True)
        assert np.array_equal(w, w2) and np.array_equal(Q, Q2), (i, w, w2)
        assert np.array_equal(np.linalg.eigvalsh(A), _n.mf_eigh(A, False)), i


def test_row_cov_noise_bitwise():
    """map_fusion.row_cov_sigmas and Noise.V with the measured floors (FLOORS_MEASURED, FLOORS_BY_METHOD, FLOORS_V3's prefixes,
    bearing_t_floor) and row_cov, against map_fusion.cpp's, bit for bit: ranged and bearing rows, with and without a covariance,
    with and without the body-frame map term."""
    import _eskf15_native as _n
    rng = random.Random(41)
    methods = list(map_fusion.FLOORS_BY_METHOD) + list(map_fusion.FLOORS_V3)[1:] + ["v3/other", "classical", "v2+net+x"]
    for i in range(600):
        C = _spd(rng, 3, 0.01, 0.4)
        u = np.array([rng.gauss(0, 1) for _ in range(3)])
        u = u / np.linalg.norm(u) * rng.choice([1.0, 1.0, 3.0])
        assert same(map_fusion.row_cov_sigmas(C, u), _n.mf_row_cov_sigmas(C, u)) == "", i
        which = i % 4
        kw = dict(row_cov=bool(i % 2), bearing_t_floor=rng.choice([None, 0.2]),
                  map_hv=rng.choice([None, tuple(map_fusion.MAP_SIGMA_HV_MEASURED)]))
        if which == 0:
            kw.update(r_floor=map_fusion.FLOORS_MEASURED[0], t_floor=map_fusion.FLOORS_MEASURED[1])
        elif which == 1:
            kw.update(floors_by_method=map_fusion.FLOORS_BY_METHOD)
        elif which == 2:
            kw.update(floors_by_prefix=map_fusion.FLOORS_V3, r_floor=map_fusion.FLOORS_MEASURED[0])
        nz = map_fusion.Noise(**kw)
        cfg = {k: getattr(nz, k) for k in ("k_r", "r_floor", "k_t", "t_floor", "map_sigma", "bearing_sigma_r", "bearing_t_scale",
                                           "normal_sigma_deg", "fit_sigma", "px_safety", "pose_cov", "cov_scale", "cov_floor_m",
                                           "cov_map_sigma", "cov_normal_floor_deg", "map_hv", "bearing_t_floor",
                                           "floors_by_method", "row_cov")}
        cfg["floors_by_prefix"] = None if nz.floors_by_prefix is None else list(nz.floors_by_prefix.items())
        pos = np.array([rng.uniform(1, 12), rng.gauss(0, 2), rng.gauss(0, 1)])
        s = map_fusion.Sighting(1.0, pos, None, range_trusted=rng.random() < 0.75, reproj_px=rng.uniform(0.2, 3), area_px=4e4,
                                range_sigma_m=rng.choice([None, 0.02, 0.3]), method=rng.choice(methods),
                                pos_cov_body=C if rng.random() < 0.7 else None)
        r, uu = float(np.linalg.norm(pos)), pos / np.linalg.norm(pos)
        q = np.array([1.0, 0.1, -0.2, 0.3])
        R = eskf15.quat_to_rot(q / np.linalg.norm(q))
        for m in (None, map_fusion.map_cov_hv(R, map_fusion.MAP_SIGMA_HV_MEASURED)):
            va, vb = nz.V(s, r=r, u=uu, map_cov_body=m), _n.mf_noise_V(cfg, s, r, uu, m)
            assert np.array_equal(va, vb), (i, which, va, vb)


def test_partial_update_bitwise():
    """eskf15.update_landmark_body_partial (the reference: Python numerics over the C++ core's correction) against the C++
    Core::update_landmark_body_partial on twin filters, bit for bit: k 1..3, one landmark or the 9t/9b alias mixture, the
    stack-axis consider states, no bias / one OU track / a list with a constant map slot, accepted and gated."""
    rng = random.Random(51)
    g9 = [np.asarray(g["p"], float) for g in GATES if g["label"] in ("9t", "9b")]
    n_acc = n_rej = 0
    for sess in range(16):
        ea, eb = FULL(spawn_yaw=0.3), FULL(spawn_yaw=0.3)
        for e in (ea, eb):
            e.seed_from_rest(np.array([0.0, 0.0, -9.81]), yaw=0.3)
        corr = sess % 3
        if corr:
            for e in (ea, eb):
                e.enable_colored_bias(0.454, max_slots=4 + sess % 2, consider=sess % 5 == 4)
        t_us = 10 ** 8
        for k_ in range(80):
            for _ in range(6):
                t_us += 5500
                a = np.array([rng.gauss(0, 0.5), rng.gauss(0, 0.5), -9.81 + rng.gauss(0, 0.5)])
                w = np.array([rng.gauss(0, 0.05) for _ in range(3)])
                ea.predict(a, w, 0.0055, t_us)
                eb.predict(a, w, 0.0055, t_us)
            k = rng.choice([1, 2, 3])
            U, R = _orth(rng, k), _spd(rng, k, 0.01, 0.3)
            g = rng.choice(GATES)
            alias = rng.random() < 0.3
            pL = np.asarray(g["p"], float)
            pb = ea.R.T @ ((0.5 * (g9[0] + g9[1]) if alias else pL) - ea.p) + np.array([rng.gauss(0, 0.3) for _ in range(3)])
            ax = (g9[0] - g9[1]) / np.linalg.norm(g9[0] - g9[1]) if alias and rng.random() < 0.6 else None
            bias = bias_c = None
            if corr:
                # the reference's keys are any hashable (the Python wrapper maps them to ids); the core's are the C++
                # fusion's own (eskf15_native.NATIVE_TRACK_ID0 - n an OU track, -1 - n a map slot)
                key = rng.choice([0, 1, 2, 3, 4, 5])
                Hb = np.array([[rng.gauss(0, 0.05) for _ in range(3)] for _ in range(k)])
                if corr == 1:
                    bias, bias_c = (("t", key), Hb), (eskf15_native.NATIVE_TRACK_ID0 - key, Hb)
                else:
                    Hm = np.array([[rng.gauss(0, 0.04) for _ in range(3)] for _ in range(k)])
                    bias = [(("t", key), Hb, False), (("m", key), Hm, True)]
                    bias_c = [(eskf15_native.NATIVE_TRACK_ID0 - key, Hb, False), (-1 - key, Hm, True)]
            cap = t_us - rng.choice([0, 30000, 200000])
            ags = rng.choice([None, 1.0, 0.0])
            ra = ea.update_landmark_body_partial(pb, U, R, None if alias else pL, cap_us=cap, att_gain_scale=ags,
                                                 alias_p_L=np.array(g9) if alias else None, consider_axis=ax, bias=bias)
            rb = eskf15.UpdateResult(*eb._f_update_landmark_body_partial(pb, U, R, pL, np.array(g9) if alias else None, cap,
                                                                         ags, ax, bias_c))
            for f in ("name", "accepted", "nis", "dof", "inflated", "dp_norm", "dv_norm", "dtheta_norm", "innov"):
                d = same(getattr(ra, f), getattr(rb, f), f)
                assert not d, (sess, k_, d)
            n_acc += int(ra.accepted)
            n_rej += int(not ra.accepted)
            assert filter_diff(ea, eb) is None, (sess, k_, filter_diff(ea, eb))
            d = cb_diff(ea, eb)
            assert not d, (sess, k_, d)
    assert n_acc > 300 and n_rej > 20, (n_acc, n_rej)
    print("  partial updates: %d accepted, %d refused" % (n_acc, n_rej))


def _partial_sessions(seeds, kw_of, n_frames=150, multi_t=False):
    stats = {}
    for seed in seeds:
        rng = random.Random(seed)
        kw, nz = kw_of(rng)
        p = Pair(rng, noise=nz, **kw)
        orig = p.a.offer

        def offer(ss, e, t, level_rp=None, _o=orig):
            r = _o(ss, e, t, level_rp=level_rp)
            for s_, rec in zip(ss, r.records):
                key = ("P" if getattr(s_, "partial", None) is not None else "F") + ":" + rec["status"] + \
                    (":acc" if rec["accepted"] else "")
                stats[key] = stats.get(key, 0) + 1
            return r
        p.a.offer = offer
        run_frames(rng, p, n_frames=n_frames, maker=sighting_partial, multi_t=multi_t)
    return stats


def test_partial_frames():
    """MapFusion(partial=True) sessions, Python against C++, bit for bit, every frame (records, filters, the colored-bias
    states): the plain partial update, the stack tie-break both ways, the image-named member, stack_kind_assoc, alias_consider,
    the OU covariance factor (partial_tau_s), the measured map term (map_sigma_hv), the partial floor and map sigma."""
    def kw_of(rng):
        kw = dict(partial=True, tau_c=rng.choice([0.0, 1.0]))
        kw.update(rng.choice([{}, dict(stack_margin=0.0), dict(stack_kind_assoc=True), dict(alias_consider=True),
                              dict(alias_consider=True, stack_kind_assoc=True, partial_map_sigma=0.055),
                              dict(partial_tau_s=0.42), dict(map_sigma_hv=(0.06, 0.027), partial_floor_m=0.02)]))
        return kw, map_fusion.Noise()
    st = _partial_sessions(range(3100, 3112), kw_of)
    assert st.get("P:matched:acc", 0) > 100, st
    assert st.get("P:duplicate", 0) > 0 and st.get("P:no_match", 0) > 0, st
    print("  partial sessions:", dict(sorted(st.items())))


def test_partial_corr_frames():
    """The partial rows' correlated error as ColoredBias states (partial_corr_tau_s / _eta, gsc-corrfus), the map term iso /
    white / bias, the consider model, and the map states (map_states: every fix's opening offset a constant slot), Python
    against C++, bit for bit, every frame."""
    def kw_of(rng):
        kw = dict(partial=True, partial_corr_tau_s=rng.choice([0.454, 0.1]), partial_corr_eta=rng.choice([0.25, 0.0]),
                  tau_c=rng.choice([0.0, 1.0]))
        nz = map_fusion.Noise()
        v = rng.choice(["iso", "white", "bias", "consider", "states", "states_hv"])
        if v in ("white", "bias"):
            kw.update(partial_corr_map=v, map_sigma_hv=rng.choice([None, (0.06, 0.027)]))
        elif v == "consider":
            kw.update(partial_corr_consider=True)
        elif v.startswith("states"):
            nz = map_fusion.Noise(map_hv=tuple(map_fusion.MAP_SIGMA_HV_MEASURED))
            kw.update(map_states=True)
            if v == "states_hv":
                kw.update(map_sigma_hv=(0.06, 0.027), alias_consider=True)
        return kw, nz
    st = _partial_sessions(range(3200, 3214), kw_of)
    assert st.get("P:matched:acc", 0) > 100, st
    print("  partial-corr sessions:", dict(sorted(st.items())))


def test_gpn_frames():
    """GPN's fusion as scored (GPN above: partial rows with the bias states, alias consider, stack-kind association, the
    mid-plane point, the measured map terms, the measured floors with the fixed bearing floor, the row covariance, the
    near-field rule, capture epochs), Python against C++, bit for bit, every frame, with multi-epoch calls."""
    st = _partial_sessions(range(3300, 3312), lambda rng: (dict(GPN, tau_c=rng.choice([0.0, 1.0])), gpn_noise()),
                           n_frames=200, multi_t=True)
    assert st.get("P:matched:acc", 0) > 100 and st.get("F:matched:acc", 0) > 100, st
    print("  GPN sessions:", dict(sorted(st.items())))


def test_partial_off_ignores_the_rows():
    """partial off (the default): a sighting's Partial is never read -- sessions with partial rows end bit for bit where the
    same rows WITHOUT their Partial leave both fusions (the default-off promise)."""
    def strip(maker):
        def m(*a):
            s = maker(*a)
            s.partial = None
            return s
        return m
    p1, p2 = Pair(random.Random(7)), Pair(random.Random(7))
    run_frames(random.Random(8), p1, n_frames=80, maker=sighting_partial)
    run_frames(random.Random(8), p2, n_frames=80, maker=strip(sighting_partial))
    assert filter_diff(p1.ea, p2.ea) is None and filter_diff(p1.eb, p2.eb) is None


def test_partial_refusals():
    """The C++ fusion refuses what the Python does (the arguments' consistency) and what it does not carry (the two-hypothesis
    stack, re-acquisition; a view correlation outside its range). view_corr WITH partial rows is accepted since 2026-12-06."""
    bad = [dict(alias_consider=True), dict(stack_kind_assoc=True), dict(map_sigma_hv=(0.06, 0.027)), dict(partial_tau_s=0.4),
           dict(partial=True, partial_corr_map="bias"), dict(partial=True, partial_corr_tau_s=0.4, partial_corr_eta=1.0),
           dict(partial=True, partial_corr_tau_s=0.4, partial_tau_s=0.4), dict(partial=True, partial_corr_map="nope"),
           dict(partial=True, stack_mh=True), dict(partial=True, reacquire=True),
           dict(view_corr=True, view_rho=(1.5, 3.5, 0.5)), dict(view_corr=True, view_rho=(0.5, 3.5, 0.5, 0.6)),
           dict(view_corr=True, view_rho_cross=2.0), dict(view_corr=True, view_rho_pp=-0.1),
           dict(view_corr=True, view_rho_partial=1.5)]
    for kw in bad:
        try:
            map_fusion_native.NativeMapFusion(GATES, cam_offset=CAM, **kw)
        except ValueError:
            continue
        raise AssertionError(f"accepted {kw}")
    map_fusion_native.NativeMapFusion(GATES, cam_offset=CAM, **GPN)
    map_fusion_native.NativeMapFusion(GATES, cam_offset=CAM, tau_c=1.0, view_corr=True, view_rho=(0.7, 1.0, 0.1, 0.2),
                                      view_rho_cross=0.25, **GPN)


def test_view_corr_partial():
    """view_corr beside GSC's partial rows (2026-12-06): a partial row's deweight counts the earlier fixes of its gate by view
    (rho = floor + (peak - floor) Gaussian), each by the share of the row's measured directions the earlier one measured
    (|Uw^T Uw_i|^2 / k), a different detector's by view_rho_cross, an earlier PARTIAL row by view_rho_pp; a full fix after partial
    rows counts them likewise (k_i / 3 x cross). From one fixed view rho is the peak, so every factor is exact."""
    gates = map_fusion.load_map()
    g1 = [g for g in gates if g["label"] == "1"][0]
    peak, cross = 0.6, 0.25

    def run(kinds, pp, partial_rho=-1.0):
        e = FULL(spawn_yaw=0.0)
        e.seed_from_rest(np.array([0.0, 0.0, -9.81]), yaw=0.0)
        kw = dict(GPN, near_field_m=0.0, capture_epochs=False)
        m = map_fusion_native.NativeMapFusion(gates, cam_offset=CAM, tau_c=1.0, view_corr=True, view_rho=(peak, 2.0, 0.1, 0.2),
                                              view_rho_cross=cross, view_rho_pp=pp,
                                              view_rho_partial=partial_rho, **kw)
        place = g1["p"] - 5.0 * np.asarray(g1["axis"], float)
        out = []
        for i, kd in enumerate(kinds):
            t = 30.0 + i / 30.0
            e.reanchor(p=place, sigma_p=0.5, why="test")
            rel = e.R.T @ (g1["p"] - e.p)
            c45 = np.sqrt(0.5)
            U = np.eye(3)[:, :2] if kd == 2 else np.array([[1.0, 0.0], [0.0, c45], [0.0, c45]])   # -2: y tilted 45 deg to z
            s = map_fusion.Sighting(t, rel, -(e.R.T @ g1["axis"]), reproj_px=0.8, area_px=3000.0,
                                    method="amodal+gsc+k2", frame=i, det=0)
            if kd != 3:
                s.partial = map_fusion.Partial(U, np.eye(2) * 0.01)
                s.point = "mid"
            else:
                s.method = "v2+net+pnp+trusted+outer"
            r = m.offer([s], e, t).records[0]
            assert r["status"] == "matched", r["status"]
            out.append(r["deweight"])
        return out

    # (from this view only a row measuring x and y matches one opening; rank 1 or y/z rows are ambiguous, never fused)
    # full, full, then a rank-2 partial: 1; 1 + peak; 1 + 2 x peak x cross x |I^T U|^2 / 2 = 1 + 2 peak cross
    f = run([3, 3, 2], pp=0.0)
    assert np.allclose(f, [1.0, 1.0 + peak, 1.0 + 2 * peak * cross], atol=1e-9), f
    # partial, partial (pp 0: the earlier partial is not counted), then a full fix: 1 + peak cross (2/3 + 2/3)
    f = run([2, 2, 3], pp=0.0)
    assert np.allclose(f, [1.0, 1.0, 1.0 + peak * cross * (4.0 / 3.0)], atol=1e-9), f
    # pp 0.5, the second row's second direction tilted 45 deg out of the first's plane: 0.5 x |U2^T U1|^2 / 2 = 0.5 x 1.5 / 2
    f = run([2, -2], pp=0.5)
    assert np.allclose(f, [1.0, 1.0 + 0.375 * peak], atol=1e-9), f
    # pp 1 (the default): the same subspace counts as the count rule's whole fix, by the view's rho
    f = run([2, 2], pp=1.0)
    assert np.allclose(f, [1.0, 1.0 + peak], atol=1e-9), f
    # view_rho_partial 1 (the default): a pair with a partial row in it is fully correlated whatever the view (GSC's measured
    # ~0.95), by the share of its directions and the cross / pp weights: as the count rule counts it
    f = run([3, 3, 2], pp=1.0, partial_rho=1.0)
    assert np.allclose(f, [1.0, 1.0 + peak, 1.0 + 2 * cross], atol=1e-9), f
    f = run([2, 2, 3], pp=1.0, partial_rho=1.0)
    assert np.allclose(f, [1.0, 2.0, 1.0 + cross * (4.0 / 3.0)], atol=1e-9), f


def main():
    if FULL is None:
        print("SKIP", SKIP)
        return 0
    fails = 0
    for name, f in sorted(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, str(e)[:3000])
    print("ALL PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
