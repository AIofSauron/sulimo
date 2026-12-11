#!/usr/bin/env python3
"""What `./sync-drone.sh DRONE push` sends is what the board reads, read from the script itself (no board needed).

    python3 tools/test_push_ships.py

Audit 2026-12-05: the day-one run file's heading table (courses/pq1/traj_loop21_yaw_tilt00_lap60.csv) was not sent because the push's
glob only took traj_loop21_yaw_tilt[0-9][0-9].csv, so the look, the first launch and preflight check 10 all stopped on the board; and the
push sent the laptop's x86-64 objects under native/detector_v2/cuda/build/. Covers: every se3 heading table a run file or profile names
(runs/*.yaml, runs/planned/*.yaml `course_se3_table`), every table, alias and paced variant the tilt manifest lists, and the manifest
itself are matched by what push() sends; native/ is sent without build directories or objects.
"""
import fnmatch
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
fails = []


def chk(ok, what, extra=""):
    print(("PASS " if ok else "FAIL ") + what + ("  " + str(extra) if extra != "" else ""))
    if not ok:
        fails.append(what)


def push_body():
    s = open(os.path.join(REPO, "sync-drone.sh"), encoding="utf-8").read()
    body = s[s.index("\npush() {"):]
    body = body[:body.index("\n}\n")]
    return re.sub(r"\\\n\s*", " ", body)          # one line per command


def words(cmd):
    return [w.strip("'\"") for w in cmd.split()]


def shipped():
    """(file patterns send_files sends, {source tree: [excludes]} send_tree sends), repo-relative"""
    files, trees = [], {}
    for line in push_body().splitlines():
        if "send_files" in line:
            w = words(line[line.index("send_files"):].split("||")[0].split(")")[0])
            files += w[2:]                       # send_files DST FILE...
        elif re.search(r"^\s*send_tree ", line):
            w = words(line.split("||")[0])
            src = w[1].replace("$HERE/", "")
            if "$BOARD" in src:                  # calibration/$BOARD: the board's own folder only
                src = src.replace("$BOARD", "gollum")
            trees[src] = w[3:]
    return files, trees


def is_shipped(rel, files, trees):
    if any(fnmatch.fnmatchcase(rel, p) for p in files):
        return True
    for src, excl in trees.items():
        if rel.startswith(src + "/"):
            parts = rel[len(src) + 1:].split("/")
            return not any(fnmatch.fnmatchcase(p, x) for p in parts for x in excl + ["__pycache__", "*.pyc", "*.so", "*.build-hash"])
    return False


files, trees = shipped()
chk(bool(files) and "native" in trees and "runs" in trees, "push() read: send_files and send_tree found", (len(files), sorted(trees)))

import yaml                                                          # noqa: E402

named = {}
for p in sorted(glob.glob(os.path.join(REPO, "runs", "*.yaml")) + glob.glob(os.path.join(REPO, "runs", "planned", "*.yaml"))):
    d = yaml.safe_load(open(p, encoding="utf-8")) or {}
    t = d.get("course_se3_table") if isinstance(d, dict) else None
    if t:
        named.setdefault(str(t), []).append(os.path.relpath(p, REPO).replace(os.sep, "/"))
chk(any("lap60" in t for t in named), "the day-one run file's paced table is among the tables the run files name", sorted(named))
for t, who in sorted(named.items()):
    chk(is_shipped(t, files, trees), f"{t} (named by {', '.join(who)}) is sent by the push")
    chk(os.path.isfile(os.path.join(REPO, t)), f"{t} is in the checkout")

man_rel = "courses/pq1/traj_loop21_yaw_tilts.json"
chk(is_shipped(man_rel, files, trees), "the tilt manifest is sent")
man = json.load(open(os.path.join(REPO, man_rel), encoding="utf-8"))
d = os.path.dirname(man["pattern"])
listed = [f"{d}/{v['file']}" for v in man["tables"].values()] + list(man.get("aliases") or {}) + [f"{d}/{k}" for k in man.get("paced") or {}]
for t in sorted(set(listed)):
    chk(is_shipped(t, files, trees), f"manifest table {t} is sent")

# every course (onboard/seqlib/course.py, 2026-12-06): its definition and every file it names are sent, and so is every table of its manifest
for cj in sorted(glob.glob(os.path.join(REPO, "courses", "*", "course.json"))):
    c = json.load(open(cj, encoding="utf-8"))
    crel = os.path.relpath(cj, REPO).replace(os.sep, "/")
    need = [crel, c["map"]["file"], c["tables"]] + [e["file"] for e in c["fusion_maps"].values()] + [e["file"] for e in c["knots"].values()]
    cm = json.load(open(os.path.join(REPO, c["tables"]), encoding="utf-8")) if os.path.isfile(os.path.join(REPO, c["tables"])) else {}
    if cm:
        cd = os.path.dirname(cm["pattern"])
        need += [f"{cd}/{v['file']}" for v in (cm.get("tables") or {}).values()] + [f"{cd}/{k}" for k in (cm.get("paced") or {})]
    for rel in sorted(set(need)):
        chk(is_shipped(rel, files, trees), f"course {c['name']}: {rel} is sent")

# the stand-ins the preflight's replay reads from the excerpt travel with it (models/), not from another drone's calibration
chk(is_shipped("tools/replay/preflight_standins.yaml", files, trees), "the replay's stand-ins are sent")
# tools/time_detector.py times every mode on the board on the registry's clips (models/probe/, sent with models/), building engines with
# onboard/net_engine.py and bundles with tools/ros2/bundle.py
for f in ("tools/time_detector.py", "tools/replay/timing_clips.yaml", "tools/preflight_day_one.py", "tools/ros2/bundle.py",
          "tools/ros2/probe_clip.py", "onboard/net_engine.py", "models/probe/timing_0185_stack.mkv"):
    chk(is_shipped(f, files, trees), f"the detector timing sends {f}")
chk(not is_shipped("calibration/frodo/camera_intrinsics.json", files, trees), "another drone's calibration is not sent (nothing on the board may need it)")
# the GSC calibration was a send_files entry (which refuses a missing file) until 2026-12-08; it now travels in the native/ tree
chk(os.path.isfile(os.path.join(REPO, "native/gsc/calib/gsc_e2l_calib.json")) and is_shipped("native/gsc/calib/gsc_e2l_calib.json", files, trees),
    "the GSC calibration is in the checkout and sent")

for rel in ("native/detector_v2/cuda/build/mask_cuda.o", "native/build/CMakeCache.txt", "native/eskf/x.o", "native/eskf/libx.a"):
    chk(not is_shipped(rel, files, trees), f"{rel}: a host build output is not sent")
for rel in ("native/build.sh", "native/detector_v2/cuda/mask_cuda.cu", "native/eskf/fusion_host.cpp"):
    chk(is_shipped(rel, files, trees), f"{rel}: a source is sent")

print("\nFAILED: " + ", ".join(fails) if fails else "\nall passed")
sys.exit(1 if fails else 0)
