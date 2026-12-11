#!/usr/bin/env python3
"""DAY ONE: a walk's solved map -> the course the drone flies, in one command (Neel 2026-12-06: the course is rebuilt with "small
discrepancies, which is why we're going to be using Slam to find the new course, and then we'll use that as the map").

    python tools/course/walked_course.py RUN_DIR|MAP_JSON [--name NAME] [--reference pq1] [--heights reference|walked]
                                         [--drop-landmark K ...] [--no-tables] [--force]
    ./walk-course gollum course [NNNN_walk] [--name NAME]                       (the same, on the newest walk ./walk-course mapped)

The walk and its solve are Alexander's (`./walk-course gollum map`: `<run>/map.json`, tools/slam/gate_slam.py). That map
names no gate (docs/runbooks/walk-the-course.md). This takes it the rest of the way, for a rebuilt course whose openings are the
reference course's (PQ1's 11, the 9t/9b stack included) moved by small amounts:

1. MATCH each landmark to the reference's named openings by geometry: one-to-one (Hungarian on 3-D distance) after the plan fit that
   takes the walk onto the reference (rotation + shift, tried from every 10 deg, the least turn of the near-best kept, as
   gate_slam.score does). Refused, saying which and why: an opening with no landmark within MATCH_M (the walk missed it, or it moved
   further than a "small" change), a match whose runner-up is within AMBIG_M of it (ambiguous), a landmark nothing matched (an extra:
   `--drop-landmark K` drops one you have looked at), a gate turned more than YAW_MAX_DEG, a stack whose two openings do not stand on
   each other.
2. THE FRAME is the walk's own: the start box where the drone sat for the walk, nose north (gate_slam.to_map), which is where it sits
   for the flight (the estimator's start pose comes from gate 1 against this map, and the start-pose check bounds it about the
   origin). The plan fit is only for matching and for the report: a whole-course offset over RIGID_WARN_M / RIGID_WARN_DEG is
   WARNED (the walk did not start in the start box facing north, or the course moved as a whole). Heights: the walk's are above the
   drone as it sat (the first keyframe), so `pad_camera_height_m` of the walk's drone (its calibration file) is subtracted to put them
   above the floor, the course map's datum. `--heights reference` (default): each opening at the reference's taped stand height
   (PQ1: 1.394 / 4.093 m: the same frames on the same stands), the walked height reported beside it and refused more than
   HEIGHT_MAX_M off; `--heights walked`: the walked heights.
3. THE STACK is one rigid frame (PQ1's gate 9: 9t and 9b coplanar, no relative yaw): its openings share the sigma-weighted plan centre
   and through-line of their two landmarks (each keeps the reference's direction of travel), so GSC's stack hypotheses (keyed on the
   labels 9t / 9b) and map fusion see one stack.
4. WRITES courses/NAME/: course_map.json (the reference's schema and race order, both laps, the walked centres and axes; `_walk`: each
   gate's landmark, sigma, sightings, crossings and its shift from the reference's survey), knots.json (the reference's spline: each
   gate knot on its walked opening, each via knot carried by its two neighbouring gates' motion), walk_map.json (the solve, copied),
   course.json (onboard/seqlib/course.py: every file by sha256); then the course's heading table per camera tilt 0-45 deg
   (tools/traj/make_tilt_tables.py --course NAME, as PQ1 has: the startup and the pad pair a tilt with its table) and the paced 0 deg
   table (make_tilt_tables.py --course NAME --tilts 0:0:5 --paced lap60 --gen-args "--v-max 4.5", what day one's first autonomous run flies, its heading and predicted gaps
   planned on THIS map) and its face-gate twin (the same with --heading face_gate: the heading facing the gate flown through, which the
   run file's `course_se3_heading: face_gate` selects), and runs/planned/ml_gsc_NAME_tilt00_lap60.yaml from runs/planned/ml_gsc_course_tilt00_lap60.yaml with
   `course: NAME` and that table. Last, the preflight's course and tilt-table checks (10) on that run file.

The tables need g++ (gen_traj): on a Windows laptop they are made through WSL (`wsl`, local.yaml `wsl_distro`, default Ubuntu-22.04).
Nothing here reads an environment variable.
"""
import argparse
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "onboard"))
sys.path.insert(0, os.path.join(REPO, "tools"))
from seqlib import course as course_mod                  # noqa: E402

MATCH_M = 1.0           # an opening's landmark within this of it, after the plan fit (a "small" move: day one's are ~0.1-0.5 m)
AMBIG_M = 1.0           # ... and the runner-up (another landmark for it, or another opening for that landmark) at least this further
YAW_MAX_DEG = 20.0      # a gate turned more than this from the reference is not the same course
HEIGHT_MAX_M = 0.5      # --heights reference: a walked height further than this from the stand's is refused (wrong match or bad solve)
RIGID_WARN_M, RIGID_WARN_DEG = 0.5, 3.0
FEW_SIGHTINGS = 30
STACK_PLAN_M, STACK_DZ_M = 1.2, 1.3      # tools/slam/tracks.py: an opening this close in plan and this far above stands on the other
TEMPLATE = "runs/planned/ml_gsc_course_tilt00_lap60.yaml"
PACE = ("lap60", "--v-max 4.5")          # the day-one table (runs/planned/ml_gsc_course_tilt00_lap60.yaml's)
DRAG = ("0.243", "0.243", "0.0")


class Refused(SystemExit):
    pass


def refuse(msg):
    raise Refused("walked_course: REFUSED: " + msg)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def yaw_of(a):
    return math.atan2(a[1], a[0])


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def rot2(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


def fit_plan(a, b):
    """(rotation angle, R, t): the rigid plan motion taking points a onto b, least squares"""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    h = (a - ca).T @ (b - cb)
    th = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    r = rot2(th)
    return th, r, cb - r @ ca


def apply(L, r, t):
    out = L.copy()
    out[:, :2] = (r @ L[:, :2].T).T + t
    return out


def match(L, R):
    """(rows, cols, theta, r, t, rms): the landmarks L onto the reference openings R, one to one, after the plan fit. Tried from
    every 10 deg about the centroids; of the fits within 2 cm + 10 % of the best, the one turning the map least (the walk's north is
    the nose at the start, as the course map's)."""
    from scipy.optimize import linear_sum_assignment
    fits = []
    for th0 in np.radians(np.arange(0, 360, 10)):
        r, t = rot2(th0), R[:, :2].mean(axis=0) - rot2(th0) @ L[:, :2].mean(axis=0)
        for _ in range(6):
            d = np.linalg.norm(apply(L, r, t)[:, None, :] - R[None, :, :], axis=2)
            rows, cols = linear_sum_assignment(d)
            th, r, t = fit_plan(L[rows, :2], R[cols, :2])
        d = np.linalg.norm(apply(L, r, t)[:, None, :] - R[None, :, :], axis=2)
        rows, cols = linear_sum_assignment(d)
        rms = float(np.sqrt(np.mean(d[rows, cols] ** 2)))
        fits.append((rms, abs(wrap(th)), rows, cols, th, r, t))
    best = min(f[0] for f in fits)
    near = [f for f in fits if f[0] <= best * 1.1 + 0.02]
    rms, _, rows, cols, th, r, t = min(near, key=lambda f: f[1])
    return rows, cols, th, r, t, rms


def pad_height(drone):
    p = os.path.join(REPO, "calibration", drone, "camera_intrinsics.json")
    try:
        h = json.load(open(p, encoding="utf-8")).get("pad_camera_height_m")
    except (OSError, ValueError) as e:
        refuse(f"the walk's drone {drone!r}: {p} unreadable ({e})")
    if h is None:
        refuse(f"{p} has no pad_camera_height_m (the lens above the floor on the pad): the walk's heights are above the drone as it "
               "sat, and without it they cannot be put above the floor")
    return float(h)


def name_ok(name):
    return re.fullmatch(r"[a-z][a-z0-9_]{1,40}", name) is not None


def solve(walk, ref, heights="reference", drop=(), drone=None):
    """The named course from a walk's map.json (dict) against the reference course (seqlib.course definition): (gates, report).
    `gates`: {label: dict(p, axis, ...)} in the walk's frame, floor datum. Refuses (Refused) as the module says."""
    refo = course_mod.openings(course_mod.own_map(ref))
    labels = [o[0] for o in refo]
    R = np.array([o[1] for o in refo], float)
    Ra = np.array([unit(o[2]) for o in refo])
    lms = [g for g in walk.get("gates", []) if int(g["landmark"]) not in set(drop)]
    missing_drop = set(drop) - {int(g["landmark"]) for g in walk.get("gates", [])}
    if missing_drop:
        refuse(f"--drop-landmark {sorted(missing_drop)}: the map has no such landmark")
    if not lms:
        refuse("the map has no landmarks")
    cam = (walk.get("walk") or {}).get("camera") or {}
    drone = drone or cam.get("drone")
    if not drone:
        refuse("the map does not say which drone walked it (walk.camera.drone): give --drone")
    h_pad = pad_height(drone)
    L = np.array([g["opening_centre_ned"] for g in lms], float)
    L[:, 2] -= h_pad                    # above the drone as it sat -> above the floor (NED: d_floor = d_walk - h_pad)
    La = np.array([unit(g["through_axis_ned"]) for g in lms])

    rows, cols, th, r, t, rms = match(L, R)
    Lt = apply(L, r, t)
    d = np.linalg.norm(Lt[:, None, :] - R[None, :, :], axis=2)
    of_ref = {int(j): int(i) for i, j in zip(rows, cols)}
    problems = []
    for j, lab in enumerate(labels):
        if j not in of_ref:
            continue
        i = of_ref[j]
        d1 = d[i, j]
        if d1 > MATCH_M:
            problems.append(f"{lab}: the nearest landmark (#{lms[i]['landmark']}) is {d1:.2f} m from it after the fit (limit "
                            f"{MATCH_M:g} m): not a small move, or the walk missed {lab} and that landmark is another gate")
            continue
        alt_lm = min([d[k, j] for k in range(len(lms)) if k != i] or [np.inf])
        alt_ref = min([d[i, k] for k in range(len(labels)) if k != j] or [np.inf])
        if min(alt_lm, alt_ref) < d1 + AMBIG_M:
            problems.append(f"{lab}: ambiguous: landmark #{lms[i]['landmark']} at {d1:.2f} m, and "
                            + (f"another landmark at {alt_lm:.2f} m" if alt_lm <= alt_ref else
                               f"that landmark is {alt_ref:.2f} m from opening {labels[int(np.argsort(d[i])[1])]}")
                            + f" (needs {AMBIG_M:g} m between them)")
    missing = [labels[j] for j in range(len(labels)) if j not in of_ref]
    extra = [i for i in range(len(lms)) if i not in set(int(x) for x in rows)]
    if missing:
        stack_tops = {s[0] for s in ref.get("stacks", [])}
        hint = (" A stack's top seen only from far merges into the opening under it (status.md: the 9t/9b merge): walk again "
                "stopping close in front of and under the stack." if stack_tops & set(missing) else
                " Walk again, stopping 3-4 m in front of it for a few seconds (docs/runbooks/walk-the-course.md).")
        problems.append(f"no landmark for {', '.join(missing)}: the walk found {len(lms)} landmarks, the course has "
                        f"{len(labels)} openings.{hint}")
    if extra:
        problems.append("landmarks that match no opening: " + "; ".join(
            f"#{lms[i]['landmark']} at N {L[i, 0]:+.2f} E {L[i, 1]:+.2f} up {-L[i, 2]:.2f} m ({lms[i].get('sightings', 0)} sightings)"
            for i in extra) + ". Look at map.html: if it is not a gate, --drop-landmark K")
    if problems:
        refuse("the walk does not name the course's openings:\n  - " + "\n  - ".join(problems))

    gates, rep = {}, []
    for j, lab in enumerate(labels):
        i = of_ref[j]
        a = La[i] * (1.0 if float(La[i] @ Ra[j]) >= 0 else -1.0)   # the line the walk measured, the way the course is raced
        a = unit([a[0], a[1], 0.0])
        dyaw = math.degrees(wrap(yaw_of(a) - yaw_of(Ra[j])))
        if abs(dyaw) > YAW_MAX_DEG:
            refuse(f"{lab} is turned {dyaw:+.1f} deg from the reference's (limit {YAW_MAX_DEG:g}): not the same course, or a bad solve")
        g = lms[i]
        gates[lab] = dict(p=L[i].copy(), axis=a, walked_p=L[i].copy(), walked_axis=a.copy(), landmark=int(g["landmark"]),
                          sigma_ned_m=g.get("sigma_ned_m"), sigma_yaw_deg=g.get("sigma_yaw_deg"), sightings=int(g.get("sightings", 0)),
                          crossings=int(g.get("crossings", 0)), fit_residual_m=float(d[i, j]))
    # the stack: one rigid frame (its openings share a plan centre and a through-line)
    for top, bot in ref.get("stacks", []):
        gt, gb = gates[top], gates[bot]
        plan = float(np.hypot(*(gt["p"] - gb["p"])[:2]))
        up = float(gb["p"][2] - gt["p"][2])
        if plan > STACK_PLAN_M or up < STACK_DZ_M:
            refuse(f"the stack {top}/{bot}: the walk puts {top} {plan:.2f} m from {bot} in plan and {up:.2f} m above it (a stack stands "
                   f"within {STACK_PLAN_M:g} m and at least {STACK_DZ_M:g} m above): one of the two is another gate, or the solve is off")
        w = []
        for g in (gt, gb):
            s = g["sigma_ned_m"] or [1.0, 1.0, 1.0]
            w.append(1.0 / max(1e-6, float(s[0]) ** 2 + float(s[1]) ** 2))
        c = (w[0] * gt["p"][:2] + w[1] * gb["p"][:2]) / (w[0] + w[1])
        # the through-line: the weighted mean of the two lines (each axis folded onto the top's direction), signs kept
        sb = 1.0 if float(gt["axis"] @ gb["axis"]) >= 0 else -1.0
        ws = [1.0 / max(1e-6, float(g["sigma_yaw_deg"] or 1.0) ** 2) for g in (gt, gb)]
        line = unit(ws[0] * gt["axis"] + ws[1] * sb * gb["axis"])
        for g, sg in ((gt, 1.0), (gb, sb)):
            g["p"][:2] = c
            g["axis"] = unit(sg * line)
            g["stack"] = f"{top}/{bot}: one frame, the plan centre and through-line of both landmarks (sigma-weighted)"
    # heights
    for j, lab in enumerate(labels):
        g = gates[lab]
        g["walked_up_m"] = float(-g["walked_p"][2])
        if heights == "reference":
            dz = float(g["walked_p"][2] - R[j, 2])
            if abs(dz) > HEIGHT_MAX_M:
                refuse(f"{lab}: walked {-g['walked_p'][2]:.2f} m above the floor, its stand puts it at {-R[j, 2]:.3f} m "
                       f"({dz:+.2f} m, limit {HEIGHT_MAX_M:g}): a wrong match or a bad solve (--heights walked flies the walk's)")
            g["p"][2] = R[j, 2]
    for j, lab in enumerate(labels):
        g = gates[lab]
        sh = g["p"] - R[j]
        rep.append(dict(gate=lab, landmark=g["landmark"], shift_ned_m=[round(float(x), 4) for x in sh],
                        shift_plan_m=round(float(np.hypot(sh[0], sh[1])), 4),
                        turn_deg=round(math.degrees(wrap(yaw_of(g["axis"]) - yaw_of(Ra[j]))), 3),
                        walked_up_m=round(g["walked_up_m"], 4), sigma_ned_m=g["sigma_ned_m"], sigma_yaw_deg=g["sigma_yaw_deg"],
                        sightings=g["sightings"], crossings=g["crossings"], fit_residual_m=round(g["fit_residual_m"], 4),
                        flags=(["few sightings"] if g["sightings"] < FEW_SIGHTINGS else [])
                        + (["not walked through"] if g["crossings"] == 0 else [])))
    rigid = dict(turn_deg=round(math.degrees(wrap(th)), 3), shift_m=[round(float(x), 4) for x in t], rms_m=round(rms, 4),
                 note="the plan fit of the walk onto the reference, used only to match; the course map stays in the walk's frame")
    return gates, dict(gates=rep, rigid=rigid, pad_camera_height_m=h_pad, drone=drone, heights=heights)


def course_map(ref, gates, name, walk_rel, walk_sha, report):
    with open(course_mod.own_map(ref), encoding="utf-8") as f:
        m = json.load(f)
    out = copy.deepcopy(m)
    out["_README"] = [
        f"COURSE {name}: the WALKED map of a rebuilt {ref['name']} course (tools/course/walked_course.py, from {walk_rel}). The openings,",
        f"their labels, race order and laps are {ref['name']}'s ({course_mod.rel(course_mod.own_map(ref))}); each opening's centre and",
        "through-axis are the walk's: the frame is where the drone sat for the walk (the start box, nose north), heights above the floor",
        f"({'each at the reference stand height, the walked one in _walk' if report['heights'] == 'reference' else 'as walked'}; the walk's",
        f"were above the drone as it sat, less pad_camera_height_m {report['pad_camera_height_m']:g} of {report['drone']}). A stack is one",
        "frame: its openings share the plan centre and through-line of both landmarks. `_walk`: per gate the landmark, its sigma (the",
        "solve's own, formal, from the pad), sightings, crossings and its shift from the reference survey. Regenerate, never hand-edit:",
        "courses/NAME/course.json records this file's sha256."]
    out["course"] = name
    out["source"] = dict(walk_map=walk_rel, walk_map_sha256=walk_sha, reference=ref["name"],
                         reference_map=course_mod.rel(course_mod.own_map(ref)), reference_map_sha256=ref["map"]["sha256"])
    out.pop("_survey", None)
    for g in out["gates"]:
        w = gates[str(g["lap_gate"])]
        g["opening_centre_ned"] = [round(float(x), 4) for x in w["p"]]
        g["through_axis_ned"] = [round(float(x), 6) for x in w["axis"]]
    out["_walk"] = report
    return out


def knots(ref, gates, cmap, name):
    """the reference's spline with every gate knot on its walked opening and every via knot carried by the motion of the gates either
    side of it (each gate's motion: its shift and its turn about its own centre; weighted by inverse square plan distance)"""
    e = ref["knots"]["nominal"]
    with open(course_mod.repo_path(e["file"]), encoding="utf-8") as f:
        k = json.load(f)
    refg = {g["gate_id"]: g for g in json.load(open(course_mod.own_map(ref), encoding="utf-8"))["gates"]}
    newg = {g["gate_id"]: g for g in cmap["gates"]}

    def motion(gid):
        a, b = refg[gid], newg[gid]
        c0, c1 = np.array(a["opening_centre_ned"], float), np.array(b["opening_centre_ned"], float)
        return c0, c1, wrap(yaw_of(b["through_axis_ned"]) - yaw_of(a["through_axis_ned"]))

    kn = k["knots"]
    gate_idx = [i for i, x in enumerate(kn) if "gate_id" in x]
    out = copy.deepcopy(k)
    for i, x in enumerate(out["knots"]):
        if "gate_id" in x:
            g = newg[x["gate_id"]]
            x["pos_ned"] = list(g["opening_centre_ned"])
            x["tangent_ned"] = [float(v) for v in unit(g["through_axis_ned"])]
        elif x["name"].startswith("via"):
            prev = max([j for j in gate_idx if j < i], default=None)
            nxt = min([j for j in gate_idx if j > i], default=None)
            p = np.array(kn[i]["pos_ned"], float)
            acc, dps, ws = np.zeros(3), 0.0, 0.0
            for j in (prev, nxt):
                if j is None:
                    continue
                c0, c1, dpsi = motion(kn[j]["gate_id"])
                w = 1.0 / max(0.25, float(np.hypot(*(p - c0)[:2])) ** 2)
                q = p - c0
                q[:2] = rot2(dpsi) @ q[:2]
                acc += w * (c1 + q)
                dps += w * dpsi
                ws += w
            x["pos_ned"] = [float(v) for v in acc / ws]
            if "tangent_ned" in x:
                tg = np.array(kn[i]["tangent_ned"], float)
                tg[:2] = rot2(dps / ws) @ tg[:2]
                x["tangent_ned"] = [float(v) for v in tg]
        elif x["name"] == "hover":
            g0 = np.array(newg[kn[gate_idx[0]]["gate_id"]]["opening_centre_ned"], float)
            v = g0[:2] - np.array(x["pos_ned"][:2], float)
            v = v / np.linalg.norm(v)
            x["tangent_ned"] = [float(v[0]), float(v[1]), 0.0]
    out["_README"] = (f"COURSE {name}: {ref['name']}'s spline ({e['file']}) on the walked map courses/{name}/course_map.json "
                      "(tools/course/walked_course.py): each gate knot at its walked opening along its walked axis; each via knot "
                      "moved and turned with the gates either side of it. Regenerate, never hand-edit (course.json hashes it).")
    out["course"] = name
    return out


def dump(obj, path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")


def wsl_distro():
    p = os.path.join(REPO, "local.yaml")
    if os.path.isfile(p):
        for line in open(p, encoding="utf-8"):
            m = re.match(r"^wsl_distro:\s*['\"]?([^'\"#\s]+)", line)
            if m:
                return m.group(1)
    return "Ubuntu-22.04"


def table_command(args):
    """`python3 make_tilt_tables.py ARGS` where it can run: it needs a Linux g++ (gen_traj), so on Windows always through WSL, never a
    MinGW g++ that happens to be on the PATH (Strawberry Perl's: no M_PI under -std=c++17, the build fails)"""
    if os.name != "nt" and shutil.which("g++"):
        return [sys.executable, "tools/traj/make_tilt_tables.py", *args]
    if os.name == "nt" and shutil.which("wsl"):
        d = wsl_distro()
        root = subprocess.run(["wsl", "-d", d, "--", "wslpath", "-a", REPO.replace("\\", "/")], capture_output=True,
                              text=True).stdout.strip()
        if root:
            return ["wsl", "-d", d, "--cd", root, "--", "python3", "tools/traj/make_tilt_tables.py", *args]
        sys.exit(f"walked_course: the tables are made in WSL, and {REPO} cannot be reached from WSL {d} (is it installed? `wsl -l`; "
                 "another distribution: wsl_distro: in local.yaml)")
    sys.exit("walked_course: no Linux g++ (gen_traj needs it). On Windows: `wsl --install Ubuntu-22.04`, then in it `sudo apt "
             "install g++ python3-numpy python3-yaml`; on Linux: the same apt line. Not on the drone: the push does "
             "not send tools/traj/")


def check_tables():
    """./walk-course DRONE prep: can this laptop make a walked course's tables? Said before the walk, not after it"""
    cmd = table_command(["--check"])
    print("+ " + " ".join(cmd), flush=True)
    if subprocess.run(cmd, cwd=REPO).returncode:
        sys.exit("walked_course: this laptop cannot make the walked course's tables (above)")


def make_tables(name):
    """the course's heading tables (make_tilt_tables.py --course NAME): one per camera tilt 0-45 deg, as PQ1 has (the startup pairs the
    planned tilt with its table, the pad picks the nearest to the tilt it measures), then the paced 0 deg day-one table beside them."""
    paced = ["--course", name, "--drag", *DRAG, "--tilts", "0:0:5", "--paced", PACE[0], "--gen-args", PACE[1]]
    steps = [["--course", name, "--drag", *DRAG], paced, paced + ["--heading", "face_gate"]]      # last: the face-gate twin
    for args in steps:
        cmd = table_command(args)
        print("+ " + " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=REPO)
        if r.returncode:
            sys.exit("walked_course: the tables were not made (above)")


def run_file(name, table_rel, report, template=TEMPLATE):
    src = open(os.path.join(REPO, template), encoding="utf-8").read().splitlines()
    body_at = next(i for i, ln in enumerate(src) if ln.startswith("drone:"))
    body = src[body_at:]
    out = []
    cont = False
    for ln in body:
        if cont and ln.startswith(" ") and ln.strip().startswith("#"):
            continue                     # the template's comment on its heading line, which names PQ1's twin
        cont = False
        if ln.startswith("drone:"):
            ln = f"drone: {report['drone']}   # the drone the course was walked with; another one: drone:=NAME at the launch"
        if ln.startswith("fc_dump:"):
            ln = f"# no fc_dump: {report['drone']}'s only dump (onboard/fc_config/{report['drone']}/) is the one read; two and none named is refused"
        if ln.startswith("course_se3_table:"):
            ln = f"course_se3_table: {table_rel}   # the course's paced tilt-0 table (made_with in courses/{name}/tilt_tables.json)"
        if ln.startswith("course_se3_heading:"):
            val = ln.split("#")[0].split(":", 1)[1].strip()
            twin = table_rel[:-len(".csv")] + "_face.csv"
            ln = (f"course_se3_heading: {val}   # table (the table's planned heading) | face_gate (its face-gate twin {twin}: the same "
                  "path, facing the gate flown through)")
            cont = True
        out.append(ln)
        if ln.startswith("profile:"):
            out.append(f"course: {name}   # THE WALKED COURSE: map, guidance's gates and spline, the se3 table all courses/{name}/ (sha256)")
    worst = max(report["gates"], key=lambda g: g["shift_plan_m"])
    head = [
        f"# runs/planned/ml_gsc_{name}_tilt00_lap60.yaml -- DAY ONE'S FIRST AUTONOMOUS RUN ON THE WALKED COURSE {name} (written by",
        "# tools/course/walked_course.py; regenerate, do not hand-edit). It is runs/planned/ml_gsc_course_tilt00_lap60.yaml (camera 0 deg up, about",
        "# a minute a lap, ml_gsc, every launch argument and node parameter unchanged) with THREE differences:",
        f"#   - drone: {report['drone']}, the drone the course was walked with, and no fc_dump: (its only dump is read);",
        f"#   - course: {name}: the estimator's map, guidance's gates and spline are courses/{name}/ (the walk of the rebuilt course,",
        f"#     named and matched to {report.get('reference', 'pq1')}'s openings; largest plan shift {worst['shift_plan_m']:.2f} m at gate {worst['gate']});",
        f"#   - course_se3_table: {table_rel}, the paced 0 deg table planned on THAT map (its heading and predicted gaps);",
        f"#     `course_se3_heading: face_gate` below flies its face-gate twin instead (made beside it, courses/{name}/tilt_tables.json).",
        "#",
        f"#   ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_{name}_tilt00_lap60.yaml              a DRY RUN (props off)",
        f"#   ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_{name}_tilt00_lap60.yaml fly:=true    PROPS ON",
        f"#   python3 tools/preflight_day_one.py --drone {report['drone']} --run runs/planned/ml_gsc_{name}_tilt00_lap60.yaml   (check 10: course + table)",
        "# No environment variable is read anywhere (CONTRIBUTING.md).",
        ""]
    path = os.path.join(REPO, "runs", "planned", f"ml_gsc_{name}_tilt00_lap60.yaml")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(head + out) + "\n")
    return path


def preflight_checks(run_rel):
    """the preflight's own check 10 rows (course, tilt table) on the written run file"""
    import types
    import preflight_day_one as pf
    args = types.SimpleNamespace(run=run_rel, profile=None, drone=None, laptop=True)
    args.profile = pf.run_file_dict(args).get("profile")
    rep = pf.Report("-", args)
    pf.check_course(rep, args)
    pf.check_tilt_table(rep, args)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("walk", help="the walk's run folder (with map.json) or its map.json")
    ap.add_argument("--name", default=None, help="the course's name (lower-case letters, digits, _; default <reference>_walked_<run number>)")
    ap.add_argument("--reference", default=course_mod.DEFAULT, help="the course that was rebuilt (default pq1): its openings, labels, "
                    "order, laps, stacks, stand heights, spline and table pace")
    ap.add_argument("--heights", choices=("reference", "walked"), default="reference",
                    help="reference (default): each opening at the reference's stand height, the walked one reported; walked: the walk's")
    ap.add_argument("--drop-landmark", type=int, action="append", default=[], metavar="K",
                    help="leave out landmark K (a thing that is not a gate: look at map.html first)")
    ap.add_argument("--drone", default=None, help="the walk's drone (default: the map's own record)")
    ap.add_argument("--no-tables", action="store_true", help="the course map, knots and definition only (no table, no run file)")
    ap.add_argument("--force", action="store_true", help="replace courses/NAME if it exists")
    a = ap.parse_args(argv)

    mp = a.walk if a.walk.endswith(".json") else os.path.join(a.walk, "map.json")
    if not os.path.isfile(mp):
        sys.exit(f"walked_course: no {mp} (./walk-course DRONE map writes it)")
    walk = json.load(open(mp, encoding="utf-8"))
    try:
        ref = course_mod.load(a.reference)
        course_mod.own_map(ref)
    except course_mod.CourseError as e:
        sys.exit(f"walked_course: {e}")
    if a.name is None:
        run = os.path.basename(os.path.dirname(os.path.abspath(mp)))
        num = re.match(r"(\d+)", run)
        a.name = f"{ref['name']}_walked_{num.group(1) if num else 'x'}"
    if not name_ok(a.name) or a.name == ref["name"]:
        sys.exit(f"walked_course: --name {a.name!r}: lower-case letters, digits and _, starting with a letter, not the reference's name")
    cdir = os.path.join(course_mod.COURSES, a.name)
    if os.path.exists(cdir) and not a.force:
        sys.exit(f"walked_course: {course_mod.rel(cdir)} exists: another --name, or --force to replace it")

    gates, report = solve(walk, ref, heights=a.heights, drop=a.drop_landmark, drone=a.drone)
    report["reference"] = ref["name"]
    report["dropped_landmarks"] = list(a.drop_landmark)
    if os.path.exists(cdir):
        shutil.rmtree(cdir)
    os.makedirs(cdir)
    wcopy = os.path.join(cdir, "walk_map.json")
    shutil.copyfile(mp, wcopy)
    cm = course_map(ref, gates, a.name, os.path.abspath(mp), course_mod.sha256(wcopy), report)
    dump(cm, os.path.join(cdir, "course_map.json"))
    dump(knots(ref, gates, cm, a.name), os.path.join(cdir, "knots.json"))
    rel = f"courses/{a.name}"
    fm = {"file": f"{rel}/course_map.json", "sha256": course_mod.sha256(os.path.join(cdir, "course_map.json"))}
    cdef = {"_README": [f"COURSE {a.name}: the walked map of a rebuilt {ref['name']} course (tools/course/walked_course.py). A run file's "
                        f"`course: {a.name}` flies these files and refuses any other (onboard/seqlib/course.py). Regenerate, never hand-edit."],
            "name": a.name, "based_on": ref["name"],
            "what": f"{ref['name']}'s openings as walked ({os.path.abspath(mp)})",
            "map": fm, "fusion_maps": {"walked": dict(fm)},
            "knots": {"nominal": {"file": f"{rel}/knots.json", "sha256": course_mod.sha256(os.path.join(cdir, "knots.json"))}},
            "tables": f"{rel}/tilt_tables.json", "keyframes_args": ref.get("keyframes_args", ""),
            "openings": list(ref["openings"]), "stacks": list(ref.get("stacks", [])), "init_gate": ref["init_gate"],
            "walk": {"file": f"{rel}/walk_map.json", "sha256": course_mod.sha256(wcopy)}}
    dump(cdef, os.path.join(cdir, "course.json"))

    print(f"course {a.name}: {len(gates)} openings named from {mp} against {ref['name']} (drone {report['drone']}, pad camera height "
          f"{report['pad_camera_height_m']:g} m, heights {a.heights})")
    rg = report["rigid"]
    print(f"the walk against {ref['name']}'s survey as a whole: turned {rg['turn_deg']:+.2f} deg, shifted N {rg['shift_m'][0]:+.2f} "
          f"E {rg['shift_m'][1]:+.2f} m (fit rms {rg['rms_m']:.3f} m)")
    if abs(rg["turn_deg"]) > RIGID_WARN_DEG or math.hypot(*rg["shift_m"]) > RIGID_WARN_M:
        print(f"WARN: the walk sits {math.hypot(*rg['shift_m']):.2f} m / {rg['turn_deg']:+.1f} deg from {ref['name']}'s survey as a "
              "whole: did it start in the start box, nose north? The map is kept in the walk's frame: the flight must start where the "
              "walk did")
    print("gate  lm   shift N    E      up    plan   turn deg  walked up  sigma N/E m   sightings  crossings  flags")
    for g in report["gates"]:
        s, sg = g["shift_ned_m"], g["sigma_ned_m"] or [float("nan")] * 3
        print(f"{g['gate']:>4}  {g['landmark']:2d}  {s[0]:+.3f} {s[1]:+.3f} {-s[2]:+.3f}  {g['shift_plan_m']:.3f}  {g['turn_deg']:+7.2f}"
              f"   {g['walked_up_m']:6.3f}    {sg[0]:.3f}/{sg[1]:.3f}   {g['sightings']:6d}   {g['crossings']:6d}     {', '.join(g['flags'])}")
    print(f"wrote {rel}/course_map.json, knots.json, walk_map.json, course.json")
    if a.no_tables:
        return 0
    make_tables(a.name)
    man = json.load(open(os.path.join(cdir, "tilt_tables.json"), encoding="utf-8"))
    tname = next(f for f, e in man["paced"].items() if e.get("heading", "table") == "table")    # the table (its twin flies by the key)
    table_rel = f"{rel}/{tname}"
    path = run_file(a.name, table_rel, report)
    run_rel = course_mod.rel(path)
    print(f"wrote {run_rel}")
    rep = preflight_checks(run_rel)
    if rep.failed():
        sys.exit(f"walked_course: the preflight's check 10 refuses {run_rel} (above)")
    cov = man["paced"][tname]["coverage"]
    print(f"\nREADY: {run_rel} (predicted on this map: worst gap {cov['gaps']['gsc']['worst_s']:.2f} s ml_gsc, "
          f"{cov['gaps']['gsc']['over_025_s']} over 0.25 s). Next: ./sync-drone.sh {report['drone']} push, then on the drone the preflight with "
          f"--run {run_rel}, a DRY run (props off), then fly:=true")
    return 0


if __name__ == "__main__":
    sys.exit(main())
