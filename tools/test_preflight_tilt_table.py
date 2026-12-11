#!/usr/bin/env python3
"""The day-one preflight's check 10 (the tilt table) judges the run file that will fly when --run names one.

    python3 tools/test_preflight_tilt_table.py

Covers preflight_day_one.check_tilt_table and --run: the profile `course` alone (25 deg, its per-tilt table) PASSes as before; the day-one
first autonomous run, runs/planned/ml_gsc_course_tilt00_lap60.yaml (0 deg, the paced table traj_loop21_yaw_tilt00_lap60.csv, Neel
2026-12-05), PASSes on ITS tilt and table and its profile becomes the preflight's; a run file whose table is planned for another tilt,
or whose table is not the file the manifest hashed, FAILs; --run with a --profile it does not build on is refused.
"""
import os
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "onboard")]

import preflight_day_one as pf                                       # noqa: E402

DAY_ONE = "runs/planned/ml_gsc_course_tilt00_lap60.yaml"
fails = []


def chk(ok, what, extra=""):
    print(("PASS " if ok else "FAIL ") + what + ("  " + str(extra) if extra != "" else ""))
    if not ok:
        fails.append(what)


class Rep:
    def __init__(self):
        self.rows = []

    def add(self, name, status, detail, fix=None, data=None):
        self.rows.append((name, status, detail))


def tilt_row(**kw):
    r = Rep()
    pf.check_tilt_table(r, types.SimpleNamespace(**kw))
    return r.rows[-1]


_, st, d = tilt_row(profile="course", run=None)
chk(st == pf.PASS and "planned camera tilt 25 deg" in d and "traj_loop21_yaw_tilt25.csv" in d, "profile course alone: 25 deg, its table", d)

_, st, d = tilt_row(profile="course", run=DAY_ONE)
chk(st == pf.PASS and "planned camera tilt 0 deg" in d and "traj_loop21_yaw_tilt00_lap60.csv" in d,
    "the day-one run file: 0 deg, the paced table, hashed in the manifest's paced entries", d)

tmp = tempfile.mkdtemp(prefix="pf_tilt_")
try:
    bad = os.path.join(tmp, "bad.yaml")
    with open(os.path.join(REPO, DAY_ONE), encoding="utf-8") as f:
        text = f.read()
    with open(bad, "w", encoding="utf-8") as f:
        f.write(text.replace("\ncamera_tilt_planned_deg: 0 ", "\ncamera_tilt_planned_deg: 25 ", 1))
    _, st, d = tilt_row(profile="course", run=bad)
    chk(st == pf.FAIL and "planned for 0 deg" in d, "a 25 deg plan with the 0 deg paced table is refused (the startup's pairing)", d)

    edited = os.path.join(tmp, "edited.yaml")
    copy = os.path.join(tmp, "traj_loop21_yaw_tilt00_lap60.csv")
    shutil.copy(os.path.join(REPO, "courses", "pq1", "traj_loop21_yaw_tilt00.csv"), copy)
    with open(edited, "w", encoding="utf-8") as f:
        f.write(text.replace("course_se3_table: courses/pq1/traj_loop21_yaw_tilt00_lap60.csv", "course_se3_table: " + copy, 1))
    _, st, d = tilt_row(profile="course", run=edited)
    chk(st == pf.FAIL, "a table outside the manifest is refused (its tilt cannot be checked)", d)
finally:
    shutil.rmtree(tmp, ignore_errors=True)


class Rep2(Rep):
    def add(self, name, status, detail, fix=None, data=None):
        self.rows.append((name, status, detail, fix))


# the paced table missing (what the board had before sync-drone.sh sent traj_loop21_yaw*.csv, audit 2026-12-05): the fix is the push,
# not a regeneration; a table that is there but edited names the paced variant's own made_with command
paced = os.path.join(REPO, "courses", "pq1", "traj_loop21_yaw_tilt00_lap60.csv")
real_isfile, real_sha = os.path.isfile, pf.os.path.isfile
try:
    pf.os.path.isfile = lambda p: False if os.path.realpath(p) == os.path.realpath(paced) else real_isfile(p)
    r = Rep2()
    pf.check_tilt_table(r, types.SimpleNamespace(profile="course", run=DAY_ONE, drone="gollum"))
    _, st, d, fix = r.rows[-1]
    chk(st == pf.FAIL and d.endswith("is missing") and "sync-drone.sh gollum push" in (fix or ""), "the paced table missing: FAIL, fix the push", (d, fix))
finally:
    pf.os.path.isfile = real_isfile
from seqlib import tilt_tables                                       # noqa: E402
real_sha = tilt_tables.table_sha256
try:
    tilt_tables.table_sha256 = lambda p: "0" * 64
    r = Rep2()
    pf.check_tilt_table(r, types.SimpleNamespace(profile="course", run=DAY_ONE, drone="gollum"))
    _, st, d, fix = r.rows[-1]
    chk(st == pf.FAIL and "does not match" in d and "--paced lap60" in (fix or ""), "the paced table edited: FAIL, fix its own made_with", (d, fix))
finally:
    tilt_tables.table_sha256 = real_sha

# --run sets the profile; a --profile it does not build on is refused before any check runs
seen = {}
real_main_steps = pf.check_identity


def stop(rep, args):
    seen.update(profile=args.profile, run=args.run)
    raise SystemExit(0)


pf.check_identity = stop
try:
    try:
        out = tempfile.mkdtemp(prefix="pf_run_")
        pf.main(["--drone", "gollum", "--laptop", "--skip-replay", "--run", DAY_ONE, "--out-dir", out])
    except SystemExit:
        pass
    finally:
        shutil.rmtree(out, ignore_errors=True)
    chk(seen.get("profile") == "course" and seen.get("run") == DAY_ONE, "--run: the run file's profile is the preflight's", seen)
    try:
        pf.main(["--drone", "gollum", "--laptop", "--run", DAY_ONE, "--profile", "course_0185"])
        chk(False, "--run with another --profile is refused")
    except SystemExit as e:
        chk(e.code == 2, "--run with a --profile it does not build on is refused", e.code)
finally:
    pf.check_identity = real_main_steps

print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAIL'}")
sys.exit(1 if fails else 0)
