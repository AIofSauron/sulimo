#!/usr/bin/env python3
"""The lost exit (map_fusion.MapFusion lost_exit_frames / lost_exit_margin, _lost_exit): a lost filter whose covariance is
honest leaves the latch on a sighting that matches ONE opening under that covariance, and on nothing weaker.

    python3 flight_client/test_lost_exit.py        (or pytest)

The PQ1 map, sightings made from a true pose (test_map_fusion.see), an ESKF15 whose estimate is off by a few metres with a
sigma past lost_sigma_m. Each case runs on the Python fusion and, where native/build.sh eskf has built it, on the C++ one
(map_fusion_native.NativeMapFusion) with the same expectations:

  1. unique   gate 3 (no parallel opening within 20 m): exits on the lost_exit_frames-th frame, the fix goes through the
              normal path (status matched, accepted), the estimate lands on the truth, the next frame is not lost;
              with the exit off the same frames stay lost (the latch)
  2. ambig.   gate 1 (gate 2 is parallel 9.6 m on): never exits
     joint    gate 1 with gate 3 in the same frame: decided jointly, exits onto the truth; the pair made inconsistent
              (each row fits an opening alone, not together) abstains
  3. weak     bearings and partial rows (k 1-2) alone never exit; a ranged row with them exits but fuses only itself
     heading  a heading error the exit allows for (30 deg at sigma 10) is not refused by the normal path after it
  4. jumping  a unique row whose implied pose jumps by more than Reloc's tol_m between frames never completes a run
  5. same     random sessions with lost spells: every frame up to the first exit is the same, bit for bit, as with the
              exit off (records, the filter's state, the counters); a session that never goes lost is identical throughout
"""
import copy
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import params                                             # noqa: E402
if params.get("AIGP_DRONE", live=True) is None:
    params.override({"AIGP_DRONE": "gollum"}, "test: test_lost_exit")
import camera_model                                       # noqa: E402
import eskf15                                             # noqa: E402
import map_fusion as mf                                   # noqa: E402
from aigp.rotations import euler_to_quat                  # noqa: E402

try:
    import eskf15_native                                  # noqa: E402
    import map_fusion_native                              # noqa: E402
    FULL = eskf15_native.make_full_class(eskf15, eskf15_native.make_native_class(eskf15))
except ImportError:
    FULL = map_fusion_native = None

GATES = mf.load_map()
BY = {g["label"]: g for g in GATES}
OFF = np.asarray(camera_model.CAM_OFFSET_BODY, float)
LOST_SIGMA = 6.0                                          # the flight's --gate-map-lost-sigma


def see(rng, labels, p_true, yaw_true, t, sig_r=0.01, sig_t=0.01, bearing=(), det0=0):
    """Ranged sightings with a normal of the named gates from the true (level) pose; `bearing` names get no normal."""
    R = mf.rot_z(yaw_true)
    out = []
    for i, lab in enumerate(labels):
        g = BY[lab]
        rel = R.T @ (g["p"] - p_true) - OFF
        r = float(np.linalg.norm(rel))
        u = rel / r
        e = rng.normal(size=3) * sig_t * r
        e = e - u * float(e @ u) + u * rng.normal() * sig_r * r
        n_w = g["axis"] * (1.0 if float((p_true - g["p"]) @ g["axis"]) > 0 else -1.0)
        if lab in bearing:
            out.append(mf.Sighting(t, OFF + u * r, None, range_trusted=False, area_px=20000.0, method="nf-pair",
                                   opening_center=True, det=det0 + i))
        else:
            out.append(mf.Sighting(t, OFF + rel + e, R.T @ n_w, reproj_px=0.8, area_px=2e6 / (r * r), method="solvepnp",
                                   det=det0 + i))
    return out


def partial_of(s, k, rng):
    """`s` as a GSC-like rank-k partial row (the measurement U^T pos_body; U a random body-frame basis)."""
    A = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(A)
    s.partial = mf.Partial(Q[:, :k], np.eye(k) * 0.05 ** 2)
    s.method = "amodal+gsc+k%d" % k
    s.point = "mid"
    return s


def filt(cls, p, yaw, sigma_p, yaw_deg=3.0):
    e = cls(spawn_yaw=yaw)
    e.seed_from_rest(np.array([0.0, 0.0, -9.80665]), yaw=yaw)
    e.p = np.asarray(p, float).copy()
    e.q = euler_to_quat(0.0, 0.0, yaw)
    P = e.P.copy()
    P[eskf15.IP, eskf15.IP] = np.eye(3) * sigma_p ** 2
    P[eskf15.ITH, eskf15.ITH] = np.diag([math.radians(0.5), math.radians(0.5), math.radians(yaw_deg)]) ** 2
    e.P = P
    return e


def kinds():
    """(name, filter class, fusion class) for each fusion this machine has."""
    out = [("python", eskf15.ESKF15, mf.MapFusion)]
    if FULL is not None:
        out.append(("native", FULL, map_fusion_native.NativeMapFusion))
    return out


def sig_h(e):
    return float(math.hypot(*np.sqrt(np.diag(e.P)[:2])))


# gate 3 (through-axis +E): the truth 6 m before it facing east; the estimate 4.3 m off with sigma 5 m per axis (sig_h 7.1)
P3, YAW3 = BY["3"]["p"] - 6.0 * BY["3"]["axis"] + np.array([0.0, 0.0, 0.05]), math.pi / 2
# gate 1 (through-axis +N, gate 2 parallel 9.6 m on): the truth 5 m before it facing north
P1, YAW1 = BY["1"]["p"] - 5.0 * BY["1"]["axis"] + np.array([0.0, 0.0, 0.05]), 0.0
OFFSET = np.array([3.5, -2.5, 0.0])


def test_unique_exits():
    for name, E, F in kinds():
        rng = np.random.default_rng(1)
        e = filt(E, P3 + OFFSET, YAW3, sigma_p=5.0)
        f = F(GATES, noise=mf.Noise(), lost_sigma_m=LOST_SIGMA, snap=False, cam_offset=OFF, lost_exit_frames=3)
        res = []
        for k in range(5):
            t = 20.0 + k / 30.0
            res.append(f.offer(see(rng, ["3"], P3, YAW3, t), e, t))
            if k == 2:
                err, sh = float(np.linalg.norm(e.p - P3)), sig_h(e)
        st = [(r.lost, r.records[0]["status"], r.records[0]["accepted"]) for r in res]
        assert [s[0] for s in st[:2]] == [True, True] and all(s[1] == "lost" for s in st[:2]), (name, st)
        assert not st[2][0] and st[2][1] == "matched" and st[2][2] and res[2].records[0]["lost"], (name, st)
        assert res[2].records[0]["gate"] == "3", (name, res[2].records[0]["gate"])
        assert f.n_lost_exit == 1 and f.lost_exits[0]["gate"] == "3" and f.lost_exits[0]["sig_h_before"] > LOST_SIGMA, name
        assert err < 0.5 and sh < LOST_SIGMA, (name, err, sh)
        assert all(not r.lost and r.records[0]["status"] == "matched" and r.records[0]["accepted"]
                   and not r.records[0]["lost"] for r in res[3:]), (name, st)
        assert float(np.linalg.norm(e.p - P3)) < 0.3, (name, float(np.linalg.norm(e.p - P3)))
        # off: the latch
        rng = np.random.default_rng(1)
        e = filt(E, P3 + OFFSET, YAW3, sigma_p=5.0)
        f = F(GATES, noise=mf.Noise(), lost_sigma_m=LOST_SIGMA, snap=False, cam_offset=OFF)
        for k in range(5):
            t = 20.0 + k / 30.0
            r = f.offer(see(rng, ["3"], P3, YAW3, t), e, t)
            assert r.lost and r.records[0]["status"] == "lost", (name, k)
        print(f"  {name}: unique gate 3 exits on frame 3, error {err:.3f} m, sigma_h {sh:.2f} m")


def test_ambiguous_stays_lost():
    for name, E, F in kinds():
        rng = np.random.default_rng(2)
        e = filt(E, P1 + OFFSET, YAW1, sigma_p=5.0)
        f = F(GATES, noise=mf.Noise(), lost_sigma_m=LOST_SIGMA, snap=False, cam_offset=OFF, lost_exit_frames=3)
        for k in range(12):
            t = 30.0 + k / 30.0
            r = f.offer(see(rng, ["1"], P1, YAW1, t), e, t)
            assert r.lost and r.records[0]["status"] == "lost", (name, k, r.records[0]["status"])
        assert f.n_lost_exit == 0, name
        print(f"  {name}: gate 1 (gate 2 parallel 9.6 m on) never exits")


def test_joint_pair():
    """Two gates in one frame: decided jointly (the shared pose error cancels, the relative geometry does not). Gate 1 alone
    is ambiguous (gate 2); seen with gate 3 the pair is unique and the exit lands on the truth. The same pair with gate 1's
    row moved 6 m sideways fits each opening alone but not jointly: the frame abstains, every frame."""
    R = mf.rot_z(YAW3)
    for name, E, F in kinds():
        rng = np.random.default_rng(4)
        e = filt(E, P3 + OFFSET, YAW3, sigma_p=5.0)
        f = F(GATES, noise=mf.Noise(), lost_sigma_m=LOST_SIGMA, snap=False, cam_offset=OFF, lost_exit_frames=2)
        for k in range(2):
            t = 40.0 + k / 30.0
            r = f.offer(see(rng, ["3", "1"], P3, YAW3, t), e, t)
        st = [(x["status"], x["gate"], x["accepted"]) for x in r.records]
        assert not r.lost and st == [("matched", "3", True), ("matched", "1", True)], (name, st)
        err = float(np.linalg.norm(e.p - P3))
        assert f.n_lost_exit == 1 and err < 0.5, (name, f.n_lost_exit, err)
        e = filt(E, P3 + OFFSET, YAW3, sigma_p=5.0)
        f = F(GATES, noise=mf.Noise(), lost_sigma_m=LOST_SIGMA, snap=False, cam_offset=OFF, lost_exit_frames=2)
        for k in range(8):
            t = 41.0 + k / 30.0
            ss = see(rng, ["3", "1"], P3, YAW3, t)
            ss[1].pos_body = ss[1].pos_body + R.T @ np.array([0.0, 6.0, 0.0])
            r = f.offer(ss, e, t)
            assert r.lost and all(x["status"] == "lost" for x in r.records), (name, k, [x["status"] for x in r.records])
        assert f.n_lost_exit == 0, name
        print(f"  {name}: gates 3 + 1 decide jointly (error {err:.3f} m); a pair that fits only apart abstains")


def test_the_exit_is_not_refused_after_it():
    """The exit's normal scale carries the heading's uncertainty; the normal path scored the same rows on the 8 deg scale, so
    with the heading 30 deg off (25 with two gates) at a sigma of 10 every third frame left LOST and none was ever fused."""
    for name, E, F in kinds():
        for labels, p, yaw, err_deg in ((["3"], P3, YAW3, 30.0), (["1", "3"], P1, YAW1, 25.0)):
            rng = np.random.default_rng(1)
            e = filt(E, p + 0.5 * OFFSET, yaw + math.radians(err_deg), sigma_p=5.0, yaw_deg=10.0)
            f = F(GATES, noise=mf.Noise(), lost_sigma_m=LOST_SIGMA, snap=False, cam_offset=OFF, lost_exit_frames=3)
            for k in range(30):
                t = 45.0 + k / 30.0
                r = f.offer(see(rng, labels, p, yaw, t), e, t)
                if k == 2:
                    st = [(x["status"], x["gate"], x["accepted"]) for x in r.records]
                    assert st == [("matched", lab, True) for lab in labels], (name, labels, st)
            err, dyaw = float(np.linalg.norm(e.p - p)), math.degrees(math.remainder(e.euler()[2] - yaw, 2 * math.pi))
            assert f.n_lost_exit == 1 and err < 0.3 and abs(dyaw) < 3.0, (name, labels, f.n_lost_exit, err, dyaw)
            print(f"  {name}: gates {labels}, heading {err_deg:g} deg off: out once, {err:.2f} m and {dyaw:+.1f} deg from the truth")


def test_weak_rows_stay_lost():
    for name, E, F in kinds():
        # bearings alone
        rng = np.random.default_rng(5)
        e = filt(E, P3 + OFFSET, YAW3, sigma_p=5.0)
        f = F(GATES, noise=mf.Noise(), lost_sigma_m=LOST_SIGMA, snap=False, cam_offset=OFF, lost_exit_frames=2)
        for k in range(8):
            t = 50.0 + k / 30.0
            r = f.offer(see(rng, ["3"], P3, YAW3, t, bearing=("3",)), e, t)
            assert r.lost and r.records[0]["status"] == "lost", (name, k)
        # partial rows (k 1, 2 and 3) alone
        rng = np.random.default_rng(6)
        prng = np.random.default_rng(7)
        e = filt(E, P3 + OFFSET, YAW3, sigma_p=5.0)
        f = F(GATES, noise=mf.Noise(), lost_sigma_m=LOST_SIGMA, snap=False, cam_offset=OFF, lost_exit_frames=2, partial=True)
        for k in range(9):
            t = 51.0 + k / 30.0
            ss = [partial_of(s, 1 + k % 3, prng) for s in see(rng, ["3"], P3, YAW3, t)]
            r = f.offer(ss, e, t)
            assert r.lost and r.records[0]["status"] == "lost", (name, k, r.records[0]["status"])
        assert f.n_lost_exit == 0 and sig_h(e) > LOST_SIGMA, name
        # a ranged row with a partial and a bearing beside it: the exit fuses the ranged row alone
        rng = np.random.default_rng(8)
        e = filt(E, P3 + OFFSET, YAW3, sigma_p=5.0)
        f = F(GATES, noise=mf.Noise(), lost_sigma_m=LOST_SIGMA, snap=False, cam_offset=OFF, lost_exit_frames=2, partial=True)
        for k in range(2):
            t = 52.0 + k / 30.0
            ss = see(rng, ["3"], P3, YAW3, t) + [partial_of(see(rng, ["3"], P3, YAW3, t, det0=1)[0], 2, prng)] \
                + see(rng, ["6"], P3, YAW3, t, bearing=("6",), det0=2)
            r = f.offer(ss, e, t)
        st = [x["status"] for x in r.records]
        assert not r.lost and st == ["matched", "lost", "lost"] and r.records[0]["accepted"], (name, st)
        assert f.n_lost_exit == 1, name
        print(f"  {name}: bearings and partial rows never exit; beside a unique ranged row they wait")


def test_jumping_pose_never_exits():
    for name, E, F in kinds():
        rng = np.random.default_rng(9)
        e = filt(E, P3 + OFFSET, YAW3, sigma_p=5.0)
        f = F(GATES, noise=mf.Noise(), lost_sigma_m=LOST_SIGMA, snap=False, cam_offset=OFF, lost_exit_frames=2)
        for k in range(10):
            t = 60.0 + k / 30.0
            p = P3 + (np.array([0.0, 2.5, 0.0]) if k % 2 else np.zeros(3))   # the implied pose jumps 2.5 m frame to frame
            r = f.offer(see(rng, ["3"], p, YAW3, t), e, t)
            assert r.lost, (name, k)
        assert f.n_lost_exit == 0, name
        print(f"  {name}: a pose that jumps past tol_m between frames never completes a run")


# ---- 5. the same as the exit off up to the first exit, bit for bit ------------------------------------------------------
def _same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b, equal_nan=True)
    if isinstance(a, float) and isinstance(b, float):
        return (a == b and math.copysign(1, a) == math.copysign(1, b)) or (a != a and b != b)
    return a == b


def _session(E, F, seed, lost_spells, n_frames=240):
    """Two fusions (exit off, exit on) on twin filters over the same random frames: the drone 6 m before gate 3, sightings of
    it (and four times in five of nothing else; else 0-3 random gates) from its TRUE pose, the estimate knocked off and its sigma widened past lost at `lost_spells` (frame: sigma_p). Returns the
    frame of the first exit (None) after checking every frame before it bit for bit."""
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    ea, eb = filt(E, P3, YAW3, 0.3), filt(E, P3, YAW3, 0.3)
    fa = F(GATES, noise=mf.Noise(), lost_sigma_m=LOST_SIGMA, snap=False, cam_offset=OFF)
    fb = F(GATES, noise=mf.Noise(), lost_sigma_m=LOST_SIGMA, snap=False, cam_offset=OFF, lost_exit_frames=3)
    t_us = 10 ** 8
    for k in range(n_frames):
        for _ in range(6):
            t_us += 5500
            a = np.array([rng.gauss(0, 0.3), rng.gauss(0, 0.3), -9.80665 + rng.gauss(0, 0.3)])
            w = np.array([rng.gauss(0, 0.02) for _ in range(3)])
            ea.predict(a, w, 0.0055, t_us)
            eb.predict(a, w, 0.0055, t_us)
        if k in lost_spells:                                 # a blind spell's end: the estimate off, its sigma wide
            dp, sp = np.array([rng.uniform(-4, 4), rng.uniform(-4, 4), 0.0]), lost_spells[k]
            for e in (ea, eb):
                e.reanchor(p=e.p + dp, sigma_p=sp, why="test")
        t = t_us * 1e-6
        p_true, yaw_t = P3, YAW3
        labels = ["3"] if rng.random() < 0.8 else             rng.sample([g["label"] for g in GATES if g["label"] not in ("9t", "9b")], rng.choice([0, 1, 2, 3]))
        ss = see(nrng, labels, p_true, yaw_t, t, bearing=tuple(l for l in labels if rng.random() < 0.2))
        sa, sb = copy.deepcopy(ss), copy.deepcopy(ss)
        n0 = fb.n_lost_exit
        ra, rb = fa.offer(sa, ea, t), fb.offer(sb, eb, t)
        if fb.n_lost_exit != n0:
            return k
        assert _same(ra.records, rb.records) and ra.lost == rb.lost, (seed, k)
        assert np.array_equal(ea.p, eb.p) and np.array_equal(ea.v, eb.v) and np.array_equal(ea.q, eb.q) \
            and np.array_equal(ea.P, eb.P), (seed, k)
        for c in ("n_offered", "n_accepted", "n_bearing", "n_reloc", "t_last_accepted"):
            assert getattr(fa, c) == getattr(fb, c), (seed, k, c)
    return None


def test_identical_until_exit():
    for name, E, F in kinds():
        exits = [_session(E, F, seed, lost_spells={55: 5.0, 130: 4.5, 200: 20.0}) for seed in range(6)]
        assert _session(E, F, 99, lost_spells={}) is None        # never lost: identical throughout
        print(f"  {name}: identical up to the first exit in 6 sessions with lost spells (first exits {exits}), "
              f"and throughout one that never goes lost")


if __name__ == "__main__":
    for fn in (test_unique_exits, test_ambiguous_stays_lost, test_joint_pair, test_the_exit_is_not_refused_after_it, test_weak_rows_stay_lost,
               test_jumping_pose_never_exits, test_identical_until_exit):
        print(fn.__name__)
        fn()
    print("ALL PASS" + ("" if FULL is not None else " (Python only: native/build.sh eskf not built)"))
