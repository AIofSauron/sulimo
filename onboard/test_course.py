#!/usr/bin/env python3
"""ONE COURSE PER RUN (seqlib/course.py, 2026-12-06): a run's fusion map, guidance gates and spline and se3 table all derive from its
course and any disagreement is refused, by sha256. No ROS, no native module, a second.

    python3 onboard/test_course.py

The hole it closes (diagnostics/2026-12-06_newcourse_timing_readiness, step 7c): a run file naming a new map alone was accepted by
bundle.py and preflight check 10, and the estimator flew the new map while guidance and the se3 table flew PQ1's.
"""
import copy
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from seqlib import course  # noqa: E402

fails = []
NAME = f"zz_test_course_{os.getpid()}"
LAP60 = "courses/pq1/traj_loop21_yaw_tilt00_lap60.csv"


def chk(ok, what, extra=""):
    print(("PASS " if ok else "FAIL ") + what + ("  " + str(extra) if extra != "" else ""))
    if not ok:
        fails.append(what)


def refused(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except course.CourseError as e:
        return str(e)
    return None


def h(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def bundle_of(map_file, knots_file, table, fusion_map=None):
    """the parts of a bundle the course check reads, as bundle.py makes them"""
    est_gates = [dict(gate_id=i, label=l, p=p, axis=course._unit(a))
                 for i, (l, p, a) in enumerate(course.openings(fusion_map or map_file))]
    rows = json.load(open(map_file))["gates"]
    kn = json.load(open(knots_file))["knots"]
    kn = kn[next(i for i, k in enumerate(kn) if "gate_id" in k):]          # course_path.race_path's knots
    return dict(est=dict(gate_map=True, gates=est_gates),
                guidance=dict(course=dict(gates=[dict(gate_id=r["gate_id"], lap=r["lap"], lap_gate=str(r["lap_gate"]),
                                                      opening_centre_ned=r["opening_centre_ned"], through_axis_ned=r["through_axis_ned"])
                                                 for r in rows],
                                          race=dict(knots=[dict(name=k["name"], pos_ned=k.get("pos_ned", [0, 0, 0])) for k in kn]),
                                          se3=dict(table=os.path.join(REPO, table)))),
                camera_tilt=dict(table_sha256=h(os.path.join(REPO, table))))


pq1 = course.load("pq1")
PMAP = os.path.join(REPO, "flight_client", "course_map_pq1.json")
PKN = os.path.join(REPO, "flight_client", "pq1_knots.json")

# PQ1, as every run has flown: unchanged values and no refusal
r = course.resolve_run("pq1")
chk(r["map"] == PMAP and r["fusion_map"] == PMAP and r["knots"] == PKN, "pq1 by default: the survey map and pq1_knots.json")
chk(course.resolve_map(pq1, "survey", False)[1] == "survey" and course.resolve_knots(pq1, "nominal", False)[1] == "nominal",
    "pq1: the values flown are left as they were ('survey', 'nominal')")
chk(course.resolve_run("pq1", gate_map_file="cam")["fusion_map"].endswith("course_map_pq1_cam.json"), "pq1: the cam map is PQ1's too")
chk(course.resolve_run("pq1", course_knots="tools/quad/line50.json")["knots"].endswith("line50.json"),
    "pq1: a spline file with the content of one of PQ1's is PQ1's")
chk(course.resolve_run("pq1", se3_table=LAP60, se3=True)["table_sha256"] == h(os.path.join(REPO, LAP60)), "pq1: the day-one lap60 table")
for t in ("courses/pq1/traj_loop21_yaw_tilt25.csv", "courses/pq1/traj_loop21_yaw.csv"):
    chk(course.resolve_run("pq1", se3_table=t, se3=True)["table"] == t, f"pq1: {os.path.basename(t)} is one of its tables")
chk(course.check_bundle(bundle_of(PMAP, PKN, LAP60)) == "pq1", "a PQ1 bundle passes the launch's check")
chk(course.check_bundle(bundle_of(PMAP, PKN, LAP60, fusion_map=os.path.join(REPO, "flight_client", "course_map_pq1_cam.json"))) == "pq1",
    "a PQ1 bundle on the cam map passes")

# a second course: PQ1 moved 0.3 m north, its own map, knots and (copied) table
d = os.path.join(course.COURSES, NAME)
try:
    os.makedirs(d)
    m = json.load(open(PMAP))
    for g in m["gates"]:
        g["opening_centre_ned"][0] += 0.3
    json.dump(m, open(os.path.join(d, "course_map.json"), "w"))
    k = json.load(open(PKN))
    for x in k["knots"]:
        if x["name"] not in ("spawn", "hover"):
            x["pos_ned"][0] += 0.3
    json.dump(k, open(os.path.join(d, "knots.json"), "w"))
    shutil.copyfile(os.path.join(REPO, LAP60), os.path.join(d, "t00_lap60.csv"))
    mf, kf, tf = (os.path.join(d, f) for f in ("course_map.json", "knots.json", "t00_lap60.csv"))
    on = dict(name=NAME, map_sha256=h(mf), knots=f"courses/{NAME}/knots.json", knots_sha256=h(kf))
    man = dict(step_deg=5, pattern=f"courses/{NAME}/t%02d.csv", aliases={}, tables={},
               paced={"t00_lap60.csv": dict(tilt_deg=0, sha256=h(tf), trajectory=dict(course=on))})
    json.dump(man, open(os.path.join(d, "tilt_tables.json"), "w"))
    rel = f"courses/{NAME}"
    cdef = dict(name=NAME, based_on="pq1", map=dict(file=f"{rel}/course_map.json", sha256=h(mf)),
                fusion_maps=dict(walked=dict(file=f"{rel}/course_map.json", sha256=h(mf))),
                knots=dict(nominal=dict(file=f"{rel}/knots.json", sha256=h(kf))), tables=f"{rel}/tilt_tables.json",
                openings=pq1["openings"], stacks=pq1["stacks"], init_gate="1")
    json.dump(cdef, open(os.path.join(d, "course.json"), "w"))
    tab = f"{rel}/t00_lap60.csv"

    r = course.resolve_run(NAME, se3_table=tab, se3=True)
    chk(r["map"] == mf and r["fusion_map"] == mf and r["knots"] == kf, "a walked course: its own map, fusion map and spline by default")
    c = course.load(NAME)
    chk(course.resolve_map(c, "survey", False)[1] == mf and course.resolve_knots(c, "nominal", False)[1] == kf,
        "... the values flown become its files (gate_map_file / course_knots derived from the course)")
    chk(course.check_bundle(dict(bundle_of(mf, kf, tab), course=course.record(r))) == NAME, "its bundle passes the launch's check")

    # every disagreement is refused
    e = refused(course.resolve_run, "pq1", gate_map_file=mf)
    chk(e is not None and "not a map of course pq1" in e, "pq1 + the new map named alone: REFUSED (the step 7c hole)", e)
    e = refused(course.resolve_run, NAME, gate_map_file="survey")
    chk(e is not None and "not a map of course" in e, "the new course + PQ1's survey map: REFUSED", e)
    e = refused(course.resolve_run, NAME, course_knots="nominal" if False else PKN)
    chk(e is not None and "not a spline of course" in e, "the new course + PQ1's knots: REFUSED", e)
    e = refused(course.resolve_run, "pq1", course_knots=kf)
    chk(e is not None and "not a spline of course pq1" in e, "pq1 + the new knots: REFUSED", e)
    e = refused(course.resolve_run, NAME, se3_table=LAP60, se3=True)
    chk(e is not None and "not one of course" in e, "the new course + PQ1's lap60 table: REFUSED", e)
    e = refused(course.resolve_run, "pq1", se3_table=tab, se3=True)
    chk(e is not None and "not one of course pq1" in e, "pq1 + the new course's table: REFUSED", e)
    e = refused(course.resolve_run, NAME, se3=True)
    chk(e is not None, "an se3 run naming no table: REFUSED", e)
    # a table of the course planned on another map (its manifest says PQ1's)
    man2 = copy.deepcopy(man)
    man2["paced"]["t00_lap60.csv"]["trajectory"]["course"]["map_sha256"] = pq1["map"]["sha256"]
    json.dump(man2, open(os.path.join(d, "tilt_tables.json"), "w"))
    e = refused(course.resolve_run, NAME, se3_table=tab, se3=True)
    chk(e is not None and "planned on another map" in e, "a table planned on another map: REFUSED", e)
    man2["paced"]["t00_lap60.csv"]["trajectory"]["course"] = dict(on, knots_sha256=h(PKN))
    json.dump(man2, open(os.path.join(d, "tilt_tables.json"), "w"))
    e = refused(course.resolve_run, NAME, se3_table=tab, se3=True)
    chk(e is not None and "spline" in e, "a table planned on another spline: REFUSED", e)
    json.dump(man, open(os.path.join(d, "tilt_tables.json"), "w"))
    # an edited table
    with open(tf, "a") as f:
        f.write("\n")
    e = refused(course.resolve_run, NAME, se3_table=tab, se3=True)
    chk(e is not None and "sha256" in e, "an edited table: REFUSED", e)
    shutil.copyfile(os.path.join(REPO, LAP60), tf)
    # the launch's check from a bundle's own content
    b = bundle_of(mf, kf, tab)
    b2 = copy.deepcopy(b)
    b2["est"]["gates"] = bundle_of(PMAP, PKN, LAP60)["est"]["gates"]
    e = refused(course.check_bundle, dict(b2, course=course.record(r)))
    chk(e is not None and "estimator gates" in e, "launch: a bundle whose estimator flies another map: REFUSED", e)
    b3 = bundle_of(mf, PKN, LAP60)
    b3["guidance"]["course"]["gates"] = bundle_of(PMAP, PKN, LAP60)["guidance"]["course"]["gates"]
    e = refused(course.check_bundle, dict(b3, course=course.record(r)))
    chk(e is not None and "guidance gates" in e, "launch: estimator on the new map, guidance on PQ1's: REFUSED", e)
    e = refused(course.check_bundle, bundle_of(mf, kf, tab))
    chk(e is not None, "launch: a bundle of the new course's files with no course record (read as pq1): REFUSED", e)
    b4 = bundle_of(PMAP, PKN, LAP60)
    b4["est"]["gates"][3]["p"] = [b4["est"]["gates"][3]["p"][0] + 0.05] + b4["est"]["gates"][3]["p"][1:]
    e = refused(course.check_bundle, b4)
    chk(e is not None, "launch: a PQ1 bundle with one estimator gate 5 cm off: REFUSED", e)
    b5 = bundle_of(PMAP, PKN, LAP60)
    b5["camera_tilt"]["table_sha256"] = "0" * 64
    e = refused(course.check_bundle, b5)
    chk(e is not None, "launch: a camera_tilt table that is not the se3 table: REFUSED", e)
    e = refused(course.load, "no_such_course")
    chk(e is not None and "pq1" in e, "an unknown course: REFUSED, naming the courses there are", e)
finally:
    shutil.rmtree(d, ignore_errors=True)

print(f"\n{'ALL PASS' if not fails else f'{len(fails)} FAIL'}")
sys.exit(1 if fails else 0)
