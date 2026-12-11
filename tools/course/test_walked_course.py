#!/usr/bin/env python3
"""tools/course/walked_course.py on made-up walk maps (no walk solve, about 5 s): a rebuilt PQ1 with every gate moved up to 0.3 m and one
turned 4 deg is named and its shifts reported; the course it writes holds together (its spline crosses its own gates, its definition
hashes its files, a run of it resolves); and every refusal fires: a missing opening (9t merged), an extra landmark (and
--drop-landmark), an ambiguous pair, a gate turned too far, a stack that does not stand, a height off its stand, an unknown drone.

    python tools/course/test_walked_course.py
"""
import contextlib
import copy
import io
import json
import math
import os
import shutil
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "onboard"))
sys.path.insert(0, os.path.join(REPO, "flight_client"))
import walked_course as wc                              # noqa: E402
from seqlib import course as course_mod                 # noqa: E402

fails = []
NAME = f"zz_test_walked_{os.getpid()}"
H_PAD = 0.085                                           # calibration/gollum: pad_camera_height_m


def chk(ok, what, extra=""):
    print(("PASS " if ok else "FAIL ") + what + ("  " + str(extra) if extra != "" else ""))
    if not ok:
        fails.append(what)


def truth(seed=1206, turn=("5", 4.0)):
    """PQ1's openings moved 0.15-0.30 m in plan (the stack as one), `turn` gate turned; {label: (p, axis)} on the floor datum"""
    rng = np.random.default_rng(seed)
    out, mv = {}, {}
    for lab, p, a in course_mod.openings(course_mod.own_map(course_mod.load("pq1"))):
        key = "9" if lab in ("9t", "9b") else lab
        if key not in mv:
            r, th = rng.uniform(0.15, 0.30), rng.uniform(0, 2 * math.pi)
            mv[key] = np.array([r * math.cos(th), r * math.sin(th), 0.0])
        a = np.array(a, float)
        if lab == turn[0]:
            c, s = math.cos(math.radians(turn[1])), math.sin(math.radians(turn[1]))
            a = np.array([c * a[0] - s * a[1], s * a[0] + c * a[1], 0.0])
        out[lab] = (np.array(p, float) + mv[key], a / np.linalg.norm(a))
    return out


def walk_map(tr, noise=0.02, seed=7, order=None, flip=("9t",)):
    """a gate_slam map.json: landmarks in a scrambled order, the walk's datum (above the drone as it sat), a little noise; `flip`:
    axes the walk measured the other way (a stack top never walked through)"""
    rng = np.random.default_rng(seed)
    labs = order or list(tr)
    perm = rng.permutation(len(labs))
    gates = []
    for k, i in enumerate(perm):
        lab = labs[i]
        p, a = tr[lab]
        q = p + rng.normal(0, noise, 3)
        q[2] += H_PAD
        a2 = -a if lab in flip else a
        gates.append(dict(landmark=k, opening_centre_ned=q.round(4).tolist(), through_axis_yaw_deg=math.degrees(math.atan2(a2[1], a2[0])),
                          through_axis_ned=[float(a2[0]), float(a2[1]), 0.0], sigma_ned_m=[0.1, 0.1, 0.07], sigma_yaw_deg=1.0,
                          crossings=0 if lab in flip else 1, sightings=200))
    return dict(frame="the first keyframe: the pad, nose along north", gates=gates, walk=dict(camera=dict(drone="gollum")))


def refused(walk, *args, **kw):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            wc.solve(walk, course_mod.load("pq1"), *args, **kw)
    except SystemExit as e:
        return str(e)
    return None


tr = truth()
ref = course_mod.load("pq1")
w = walk_map(tr)
gates, rep = wc.solve(w, ref)
labs = [o[0] for o in course_mod.openings(course_mod.own_map(ref))]
chk(sorted(gates) == sorted(labs), "every PQ1 opening named from a scrambled walk", sorted(gates))
err = max(float(np.hypot(*(gates[l]["p"] - tr[l][0])[:2])) for l in labs if l not in ("9t", "9b"))
chk(err < 0.08, "each named opening lands on its moved truth (plan, < 8 cm with 2 cm noise)", f"{err:.3f}")
byg = {g["gate"]: g for g in rep["gates"]}
pq1 = {o[0]: np.array(o[1]) for o in course_mod.openings(course_mod.own_map(ref))}
want = float(np.hypot(*(tr["2"][0] - pq1["2"])[:2]))
chk(abs(byg["2"]["shift_plan_m"] - want) < 0.06, "the report gives each gate's shift from PQ1's survey", (byg["2"]["shift_plan_m"], want))
chk(abs(byg["5"]["turn_deg"] - 4.0) < 1.0, "a gate turned 4 deg is reported turned ~4 deg", byg["5"]["turn_deg"])
chk(float(gates["9t"]["axis"] @ np.array(course_mod.openings(course_mod.own_map(ref))[8][2])) > 0.99,
    "9t's direction of travel is PQ1's (southbound) though the walk measured it the other way")
chk(np.allclose(gates["9t"]["p"][:2], gates["9b"]["p"][:2]) and abs(float(gates["9t"]["axis"][:2] @ gates["9b"]["axis"][:2]) + 1) < 1e-9,
    "the stack is one frame: 9t and 9b share a plan centre and a through-line, opposite ways")
chk(abs(gates["1"]["p"][2] + 1.394) < 1e-9 and abs(gates["9t"]["p"][2] + 4.093) < 1e-9, "heights: the reference stands (1.394, 4.093)")
chk(abs(byg["1"]["walked_up_m"] - 1.394) < 0.08, "the walked height is put above the floor (pad_camera_height_m off)", byg["1"]["walked_up_m"])
gw, _ = wc.solve(w, ref, heights="walked")
chk(abs(gw["1"]["p"][2] - tr["1"][0][2]) < 0.08, "--heights walked flies the walk's heights", gw["1"]["p"][2])

# the frame: a walk that started 0.4 m off and turned 2 deg is matched, and kept in its own frame (warned, not refused)
w2 = copy.deepcopy(w)
for g in w2["gates"]:
    p = np.array(g["opening_centre_ned"])
    p[:2] = wc.rot2(math.radians(2.0)) @ p[:2] + np.array([0.4, -0.1])
    g["opening_centre_ned"] = p.tolist()
g2, rep2 = wc.solve(w2, ref)
chk(abs(rep2["rigid"]["turn_deg"] + 2.0) < 0.3, "a walk turned 2 deg is matched; the fit says so", rep2["rigid"])
chk(abs(g2["1"]["p"][0] - np.array(w2["gates"][[g["landmark"] for g in w2["gates"]].index(byg["1"]["landmark"])]
                                       ["opening_centre_ned"])[0]) < 1e-9, "... and the course map stays in the walk's frame")

# refusals
w3 = copy.deepcopy(w)
w3["gates"] = [g for g in w3["gates"] if g["landmark"] != byg["9t"]["landmark"]]
m = refused(w3)
chk(m is not None and "no landmark for 9t" in m and "stack" in m, "a walk that lost 9t (merged into 9b) is refused, naming 9t and the stack", m)
w4 = copy.deepcopy(w)
w4["gates"].append(dict(landmark=99, opening_centre_ned=[30.0, -8.0, -1.3], through_axis_ned=[1, 0, 0], sightings=12, crossings=0))
m = refused(w4)
chk(m is not None and "#99" in m and "--drop-landmark" in m, "an extra landmark is refused, named, with --drop-landmark offered", m)
chk(refused(w4, drop=[99]) is None, "--drop-landmark 99 then names the course")
w5 = copy.deepcopy(w)
g = copy.deepcopy(next(x for x in w5["gates"] if x["landmark"] == byg["3"]["landmark"]))
g["landmark"] = 98
g["opening_centre_ned"] = (np.array(g["opening_centre_ned"]) + [0.5, 0.3, 0.0]).tolist()
w5["gates"].append(g)
m = refused(w5)
chk(m is not None and "3" in m, "two landmarks where gate 3 stands are refused (ambiguous or extra)", m)
w6 = copy.deepcopy(w)
g = next(x for x in w6["gates"] if x["landmark"] == byg["4"]["landmark"])
y = math.atan2(g["through_axis_ned"][1], g["through_axis_ned"][0]) + math.radians(30)
g["through_axis_ned"] = [math.cos(y), math.sin(y), 0.0]
m = refused(w6)
chk(m is not None and "turned" in m and "4 is" in m, "a gate turned 30 deg is refused", m)
w7 = copy.deepcopy(w)
g = next(x for x in w7["gates"] if x["landmark"] == byg["9t"]["landmark"])
g["opening_centre_ned"][0] += 2.0
m = refused(w7)
chk(m is not None, "a 9t 2 m off its stack is refused", m)
w8 = copy.deepcopy(w)
g = next(x for x in w8["gates"] if x["landmark"] == byg["6"]["landmark"])
g["opening_centre_ned"][2] -= 0.7
m = refused(w8)
chk(m is not None and "stand" in m, "a gate walked 0.7 m above its stand is refused (--heights reference)", m)
w9 = copy.deepcopy(w)
w9["walk"]["camera"]["drone"] = "nosuchdrone"
chk(refused(w9) is not None, "a walk whose drone has no calibration (no pad height) is refused")
w10 = copy.deepcopy(w)
g = next(x for x in w10["gates"] if x["landmark"] == byg["7"]["landmark"])
g["opening_centre_ned"][0] += 1.6
m = refused(w10)
chk(m is not None and "7" in m, "a gate 1.6 m from where PQ1 had it is refused (not a small move)", m)

# the whole command (no tables: g++ and minutes): the course it writes holds together
d = os.path.join(REPO, "courses", NAME)
tmp = os.path.join(REPO, "courses", NAME + "_walk")
try:
    os.makedirs(tmp, exist_ok=True)
    json.dump(w, open(os.path.join(tmp, "map.json"), "w"))
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rc = wc.main([os.path.join(tmp, "map.json"), "--name", NAME, "--no-tables"])
    chk(rc == 0 and os.path.isfile(os.path.join(d, "course.json")), "walked_course.py writes courses/NAME/", out.getvalue()[-300:])
    c = course_mod.load(NAME)
    for k in ("map",):
        chk(course_mod.sha256(course_mod.repo_path(c[k]["file"])) == c[k]["sha256"], "course.json hashes its map")
    r = course_mod.resolve_run(NAME)
    chk(r["map"].endswith("course_map.json") and r["knots"].endswith("knots.json"), "a run of the course resolves to its own map and knots")
    import course_path
    race = course_path.race_path(r["knots"])
    try:
        course_path.CoursePath(np.array([0.0, 0.0, -1.39]), race).progress(map_path=r["map"])
        ok = True
    except AssertionError as e:
        ok = str(e)
    chk(ok is True, "its spline crosses its own gates (course_progress agrees knots and map)", ok)
    # a path built for the course carries its map: the tracker's own progress() (geo_tracker, native_ctl, bundle.py's law check) counts
    # the course's crossings, not PQ1's (bundle.py refused the walked run file with "knots and map disagree" before 2026-12-06's fix)
    try:
        course_path.CoursePath(np.array([0.0, 0.0, -1.39]), race, course_map=r["map"]).progress()
        ok = True
    except AssertionError as e:
        ok = str(e)
    chk(ok is True, "CoursePath(course_map=the course's map).progress() builds without naming the map again", ok)
    try:
        course_path.CoursePath(np.array([0.0, 0.0, -1.39]), race).progress()
        ok = None
    except AssertionError as e:
        ok = str(e)
    chk(ok is not None, "the same path with PQ1's map (no course_map) is refused: knots and map disagree", ok)
    import geo_tracker
    try:
        geo_tracker.make_course_law(course_path.CoursePath([0.0, 0.0, -1.0], race, course_map=r["map"]), geo_tracker.GeoGains())
        ok = True
    except AssertionError as e:
        ok = str(e)
    chk(ok is True, "the course law builds on the walked path (bundle.py's check)", ok)
    cm = json.load(open(r["map"]))
    chk([str(g["lap_gate"]) for g in cm["gates"] if g["lap"] == 0] == labs and len(cm["gates"]) == 23,
        "its map keeps PQ1's labels (9t / 9b for GSC and the fusion), order and both laps")
    chk("_walk" in cm and all("sigma_ned_m" in g for g in cm["_walk"]["gates"]), "its map records each gate's walked sigma and shift")
    try:
        course_mod.resolve_run(NAME, gate_map_file="survey")
        m = None
    except course_mod.CourseError as e:
        m = str(e)
    chk(m is not None and "not a map of course" in m, "the walked course with PQ1's map named is refused", m)
    try:
        course_mod.resolve_run("pq1", gate_map_file=r["map"])
        m = None
    except course_mod.CourseError as e:
        m = str(e)
    chk(m is not None, "PQ1 with the walked map named alone is refused (the 2026-12-06 step 7c hole)", m)
    with open(r["map"], "a") as f:
        f.write(" ")
    try:
        course_mod.resolve_run(NAME)
        m = None
    except course_mod.CourseError as e:
        m = str(e)
    chk(m is not None and "edited or regenerated alone" in m, "a hand-edited course map is refused (sha256)", m)
    # the heading (course_se3_heading, 2026-12-06): the tables step makes the paced table's face-gate twin too, and the run file
    # written keeps the template's heading key, its comment naming THIS course's twin (not PQ1's)
    import inspect
    chk("--heading\", \"face_gate\"" in inspect.getsource(wc.make_tables), "make_tables makes the paced table's face-gate twin")
    trel = f"courses/{NAME}/traj_{NAME}_yaw_tilt00_lap60.csv"
    rpath = wc.run_file(NAME, trel, {"gates": [{"gate": "1", "shift_plan_m": 0.1}], "reference": "pq1", "drone": "gimli"})
    txt = open(rpath, encoding="utf-8").read()
    cfg = yaml.safe_load(txt)
    chk(cfg["drone"] == "gimli" and "fc_dump" not in cfg and "--drone gimli" in txt,
        "the walked run file is the walk's drone's, with no other drone's FC dump", (cfg["drone"], cfg.get("fc_dump")))
    head = [ln for ln in txt.splitlines() if ln.startswith("course_se3_heading:")]
    chk(len(head) == 1 and head[0].split("#")[0].split(":", 1)[1].strip() == "table"
        and f"courses/{NAME}/traj_{NAME}_yaw_tilt00_lap60_face.csv" in head[0] and "traj_loop21" not in txt.split("course_se3_heading:")[1],
        "the walked run file flies `course_se3_heading: table`, its comment naming the course's own twin", head)
finally:
    shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(tmp, ignore_errors=True)
    rp = os.path.join(REPO, "runs", "planned", f"ml_gsc_{NAME}_tilt00_lap60.yaml")
    if os.path.isfile(rp):
        os.remove(rp)

print(f"\n{'ALL PASS' if not fails else f'{len(fails)} FAIL'}")
sys.exit(1 if fails else 0)
