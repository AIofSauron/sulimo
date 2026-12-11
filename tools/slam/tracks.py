#!/usr/bin/env python3
"""Example gate courses that are not PQ1: the truth a synthetic walk (synthetic_walk.py --track) is made from and scored against.

Each is a course map in flight_client/course_map_pq1.json's schema, the fields the walk and gate_slam.score read: lap 0's gates in race
order, each with a `name`, its opening's centre (NED, m: the floor at d = 0, the start box at the origin, the nose along north at the
start) and its through-axis, the way it is raced. Every gate is PQ1's frame (2.69875 m outer, 1.4986 m inner, cm.GATE_*) on a stand:
1.394 m to the opening's centre, 4.093 m for the top of a double stack, as PQ1's are. Nothing here is a real course.

    python tools/slam/tracks.py                       # list them, with each one's checks
    python tools/slam/tracks.py oval --out oval.json  # one as a course map (also random:SEED)

A track is named (`oval`, `random:3`) or is any course map file, PQ1's included: `load(spec)`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PQ1 = REPO / "flight_client" / "course_map_pq1.json"

STAND_M = 1.394               # a gate on PQ1's stand: the opening's centre above the floor
STACK_M = 4.093               # the top opening of a double stack (PQ1's 9t)
OUTER_HALF_M = 2.69875 / 2.0  # camera_measure.GATE_OUTER_HALF_M
STACK_PLAN_M = 1.2            # an opening this close in plan to a lower one stands on it (gate_slam's merge_m)
STACK_DZ_M = 1.3              # ... and at least this far above it


def _gate(name, n, e, heading_deg, h=STAND_M):
    y = math.radians(heading_deg)
    return dict(name=str(name), lap=0, lap_gate=str(name), opening_centre_ned=[round(float(n), 4), round(float(e), 4), round(-float(h), 4)],
                through_axis_ned=[round(math.cos(y), 6), round(math.sin(y), 6), 0.0])


def _heading(dn, de):
    return math.degrees(math.atan2(de, dn))


def _course(name, description, gates, middle=None):
    """A course map: the gates in race order, and (for --pattern middle) the open floor to turn on."""
    if middle is None:
        c = np.array([g["opening_centre_ned"][:2] for g in gates]).mean(axis=0)
        middle = [c.round(2).tolist()]
    return {"_README": [description, "A test track for the synthetic walk (tools/slam/tracks.py), not a real course. The frame: the start box "
                        "at the origin, north the way the nose points at the start, the floor at d = 0."],
            "schema_version": 1, "course": name, "frame": "world_ned", "gates": gates, "walk": {"middle_spots": middle}}


# ------------------------------------------------------------------------------------------------ the named tracks
def oval():
    """Eight gates round a 28 x 16 m oval, each facing along it: the plain loop, closed by coming back to the first gate."""
    cn, ce, a, b = 16.0, 6.0, 14.0, 8.0
    gates = []
    for i in range(8):
        th = math.radians(270.0 + 45.0 * i)
        gates.append(_gate(f"O{i + 1}", cn + a * math.cos(th), ce + b * math.sin(th), _heading(-a * math.sin(th), b * math.cos(th))))
    return _course("oval", "Eight gates round a 28 x 16 m oval, raced clockwise from above.", gates, middle=[[16.0, 6.0]])


def slalom():
    """Seven gates weaving north, 7 m apart and 6 m from side to side, each turned 25 deg toward the next: one way out, 48 m, no loop to
    close, and each gate seen through or past the ones before it."""
    gates = []
    for k in range(7):
        e = -3.0 if k % 2 == 0 else 3.0
        gates.append(_gate(f"S{k + 1}", 6.0 + 7.0 * k, e, 25.0 if e < 0 else -25.0))
    return _course("slalom", "Seven gates weaving north, 7 m apart and 6 m side to side, one way out to 48 m.", gates,
                   middle=[[13.0, 0.0], [27.0, 0.0], [41.0, 0.0]])


def lanes():
    """Two straight lanes 8 m apart, five gates each, 8 m apart: north up the first, south down the second. Every gate is identical and
    in line with four others, and the two lanes are mirror images: the hardest layout for matching a sighting to a gate by place."""
    gates = [_gate(f"L{k + 1}", 6.0 + 8.0 * k, 0.0, 0.0) for k in range(5)]
    gates += [_gate(f"L{k + 6}", 38.0 - 8.0 * k, 8.0, 180.0) for k in range(5)]
    return _course("lanes", "Two straight lanes of five gates, 8 m apart, up one and down the other.", gates,
                   middle=[[14.0, 4.0], [30.0, 4.0]])


def figure8():
    """Eight gates on a figure of eight 30 m across: two lobes and a crossing in the middle, which the walk passes twice."""
    A, B, n0 = 15.0, 18.0, 14.0
    gates = []
    for i, t in enumerate(math.pi / 8 * np.array([1, 2, 4, 6, 9, 10, 12, 14])):
        n, e = n0 + 0.5 * B * math.sin(2 * t), A * math.sin(t)
        gates.append(_gate(f"F{i + 1}", n, e, _heading(B * math.cos(2 * t), A * math.cos(t))))
    return _course("figure8", "Eight gates on a figure of eight, 30 m across, crossing itself in the middle.", gates,
                   middle=[[14.0, 7.5], [14.0, -7.5]])


def stacks():
    """Heights and neighbours: two double stacks (a top opening 2.7 m over a bottom one, raced the other way), a gate on a tall stand
    (its opening 2.6 m up, out of reach of a walk), and a double-wide pair (two frames side by side, 2.9 m apart), round a 26 x 16 m loop."""
    gates = [
        _gate("A", 7.0, -6.0, 0.0),
        _gate("Bb", 19.0, -6.0, 0.0),
        _gate("C", 27.0, 2.0, 90.0, h=2.6),
        _gate("Dl", 19.0, 10.0, 180.0), _gate("Dr", 19.0, 12.9, 180.0),
        _gate("Eb", 8.0, 11.0, 180.0),
        _gate("Et", 8.0, 11.0, 0.0, h=STACK_M),
        _gate("Bt", 19.0, -6.0, 180.0, h=STACK_M),
    ]
    return _course("stacks", "Two double stacks, a gate 2.6 m up and a double-wide pair round a 26 x 16 m loop.", gates,
                   middle=[[14.0, 3.0]])


def big():
    """Six gates round a 100 x 50 m oval, about 41 m apart: half way between two gates neither is in range (the walk sees gates to 18 m),
    so the walk dead-reckons for 10-20 s at a time."""
    cn, ce, a, b = 52.0, 20.0, 50.0, 25.0
    gates = []
    for i in range(6):
        th = math.radians(240.0 + 60.0 * i)
        gates.append(_gate(f"G{i + 1}", cn + a * math.cos(th), ce + b * math.sin(th), _heading(-a * math.sin(th), b * math.cos(th))))
    return _course("big", "Six gates round a 100 x 50 m oval, about 41 m apart: gaps with no gate in range.", gates,
                   middle=[[52.0, 20.0]])


def tight():
    """Nine gates in an 18 x 23 m room, 4.5-6 m apart, at every angle: a technical course, where most frames have several gates in them
    and a leg between two gates often has to go round a third."""
    rows = [(5.0, 0.0, 0.0), (10.0, 3.0, 45.0), (11.0, 9.0, 0.0), (16.5, 11.0, 90.0), (20.0, 6.0, 200.0), (15.5, 2.0, 225.0),
            (12.0, -4.5, 180.0), (6.5, -7.0, 135.0), (2.5, -12.0, 270.0)]
    gates = [_gate(f"T{i + 1}", n, e, y) for i, (n, e, y) in enumerate(rows)]
    return _course("tight", "Nine gates in an 18 x 23 m room, 4.5-6 m apart, at every angle.", gates, middle=[[11.0, 2.0]])


def random_track(seed, n=10, box_n=36.0, box_e=30.0, min_sep=6.0, stack=True):
    """A seeded random course: `n` openings in a box_n x box_e m field in front of the start, at least `min_sep` apart in plan, raced in
    nearest-neighbour order from the start, each facing within 40 deg of the way on to the next gate; with `stack`, one of them gets a
    top opening raced the other way."""
    rng = np.random.default_rng(1000 + int(seed))
    pts = []
    while len(pts) < n:
        q = np.array([rng.uniform(5.0, 5.0 + box_n), rng.uniform(-box_e / 2, box_e / 2)])
        if np.hypot(*q) < 6.0 or any(np.linalg.norm(q - p) < min_sep for p in pts):
            continue
        pts.append(q)
    order, here, left = [], np.zeros(2), list(range(n))
    while left:
        k = min(left, key=lambda i: np.linalg.norm(pts[i] - here))
        order.append(k)
        left.remove(k)
        here = pts[k]
    pts = [pts[k] for k in order]
    gates = []
    for i, p in enumerate(pts):
        nxt = pts[(i + 1) % n]
        y = _heading(*(nxt - p)) + rng.uniform(-40.0, 40.0)
        gates.append(_gate(f"R{i + 1}", p[0], p[1], y))
    if stack:
        k = int(rng.integers(1, n - 1))
        b = gates[k]
        a = b["through_axis_ned"]
        gates.append(_gate(f"R{k + 1}t", b["opening_centre_ned"][0], b["opening_centre_ned"][1], _heading(-a[0], -a[1]), h=STACK_M))
    return _course(f"random:{seed}", f"A random course (tools/slam/tracks.py random_track, seed {seed}): {n} gates in a {box_n:g} x {box_e:g} m "
                   f"field, at least {min_sep:g} m apart" + (", one with a top opening" if stack else "") + ".", gates)


NAMED = {"oval": oval, "slalom": slalom, "lanes": lanes, "figure8": figure8, "stacks": stacks, "big": big, "tight": tight}
STUDY = ("pq1", "oval", "slalom", "lanes", "figure8", "stacks", "big", "tight", "random:1", "random:2", "random:3")


def course_map(spec):
    """A track's course map (a dict): a name in NAMED, random:SEED, pq1, or a course map file."""
    spec = str(spec)
    if spec == "pq1":
        return json.loads(PQ1.read_text(encoding="utf-8"))
    if spec in NAMED:
        return NAMED[spec]()
    if spec.startswith("random:"):
        return random_track(int(spec.split(":", 1)[1]))
    p = Path(spec)
    if not p.is_file() and (REPO / p).is_file():
        p = REPO / p
    if not p.is_file():
        raise SystemExit(f"track {spec!r}: one of {', '.join(NAMED)}, random:SEED, pq1, or a course map file")
    return json.loads(p.read_text(encoding="utf-8"))


def openings(m):
    """lap 0's openings of a course map in race order: (name, centre, unit through-axis). A gate's `name` if it has one, else its
    lap_gate (an old map's bare 9 is 9t above 3 m and 9b below, as gate_slam.load_reference reads it)."""
    out = []
    for g in m["gates"]:
        if g.get("lap", 0) != 0:
            continue
        c, a = np.array(g["opening_centre_ned"], float), np.array(g["through_axis_ned"], float)
        name = str(g["name"]) if "name" in g else str(g["lap_gate"])
        if name == "9" and "name" not in g:
            name = "9t" if -c[2] > 3 else "9b"
        out.append((name, c, a / np.linalg.norm(a)))
    return out


def stacked_on(gates):
    """The openings that stand on a lower one (within STACK_PLAN_M in plan, at least STACK_DZ_M above it): PQ1's 9t."""
    out = set()
    for name, c, _ in gates:
        for other, c2, _ in gates:
            if other != name and np.hypot(*(c - c2)[:2]) < STACK_PLAN_M and -c[2] - (-c2[2]) >= STACK_DZ_M:
                out.add(name)
    return out


def _segment(c, a):
    """A frame in plan: its two outer edges."""
    r = np.array([-a[1], a[0]]) / np.hypot(a[0], a[1])
    return c[:2] - OUTER_HALF_M * r, c[:2] + OUTER_HALF_M * r


def _seg_dist(p, a, b):
    ab = b - a
    u = np.clip(float((p - a) @ ab) / float(ab @ ab), 0.0, 1.0)
    return float(np.linalg.norm(a + u * ab - p))


def check(m):
    """(errors, warnings) for a course map as a walk's truth. Errors break what the solver assumes of gates (gate_slam.py's docstring:
    upright, at least 1.2 m apart in plan unless 1.3 m above one another) or put two frames through each other; warnings are a walk's
    stands (3.5-4 m before a gate and 4 m behind it) within a metre of another frame."""
    gates = openings(m)
    err, warn = [], []
    names = [g[0] for g in gates]
    if len(set(names)) != len(names):
        err.append(f"names repeat: {sorted(n for n in set(names) if names.count(n) > 1)}")
    for name, c, a in gates:
        if abs(a[2]) > 1e-6:
            err.append(f"{name}: through-axis not level")
        if np.hypot(*c[:2]) < 3.0:
            err.append(f"{name}: {np.hypot(*c[:2]):.1f} m from the start")
    for i, (n1, c1, a1) in enumerate(gates):
        for n2, c2, a2 in gates[i + 1:]:
            plan, dz = float(np.hypot(*(c1 - c2)[:2])), abs(float(c1[2] - c2[2]))
            if plan < STACK_PLAN_M and dz < STACK_DZ_M:
                err.append(f"{n1} and {n2}: {plan:.2f} m apart in plan and {dz:.2f} m in height")
            if dz < 2 * OUTER_HALF_M - 0.01:
                s1, s2 = _segment(c1, a1), _segment(c2, a2)
                d = min(_seg_dist(s1[0], *s2), _seg_dist(s1[1], *s2), _seg_dist(s2[0], *s1), _seg_dist(s2[1], *s1))
                if d < 0.05 and plan > STACK_PLAN_M:
                    err.append(f"{n1} and {n2}: the frames touch or cross in plan")
    high = stacked_on(gates)
    for name, c, a in gates:
        if name in high:
            continue
        for what, p in (("front stand", c[:2] - 3.75 * a[:2]), ("back stand", c[:2] + 4.0 * a[:2])):
            for other, c2, a2 in gates:
                if other == name:
                    continue
                d = _seg_dist(p, *_segment(c2, a2))
                if d < 1.0:
                    warn.append(f"{name}'s {what} is {d:.2f} m from {other}'s frame")
    return err, warn


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("track", nargs="?", default=None, help="one track to write (a name, random:SEED, pq1, or a course map file)")
    ap.add_argument("--out", default=None, help="write it here as a course map")
    a = ap.parse_args()
    if a.track:
        m = course_map(a.track)
        text = json.dumps(m, indent=1)
        if a.out:
            Path(a.out).write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return
    for spec in STUDY:
        m = course_map(spec)
        g = openings(m)
        e, w = check(m)
        xy = np.array([c[:2] for _, c, _ in g])
        span = xy.max(axis=0) - xy.min(axis=0)
        print(f"{spec:10s} {len(g):2d} openings, {span[0]:4.0f} x {span[1]:3.0f} m" + (f"; ERRORS: {e}" if e else "") + (f"; {w}" if w else ""))
    sys.exit(0)


if __name__ == "__main__":
    main()
