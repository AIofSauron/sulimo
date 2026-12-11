#!/usr/bin/env python3
"""A flight of the ROS 2 graph against the regression baseline (stage R4 of
docs/architecture/cpp-port-and-ros2.md).

    python3 -s tools/ros2/compare.py CASE_DIR --case normal

CASE_DIR is what tools/ros2/fly.py wrote: console.txt (the launch's console) and runs/. The
reference is regression/baseline/<case>: what the flown stack computed for the same command line.

The Python process is held to the baseline bit for bit (tools/replay/run.py check). A ROS run
cannot be: it flies on the wall clock, its modules exchange messages (one tick of latency at each
seam), and its simulator is a different plant (sim_node moves in three dimensions; the fake FC of
the baseline only rises). So this compares BEHAVIOUR, and says which of its checks are exact:

    phases     the sequence of phases, exactly
    verdict    PREFLIGHT's checks: the same names in the same order with the same PASS/WARN/FAIL
    events     how many of each decisive kind (engage, liftoff, KILL, handback, map_init, ...)
    flight     meta.json against flights.json: engaged, handback, killed, the end reason and the
               land reason (their text, with the measured numbers in it masked)
    schema     every topic the baseline logged is logged, with the same fields in the same order
    timing     each phase's duration beside the baseline's: reported, not judged

`plant` marks a difference that follows from the simulator's plant, not from the stack: a case
whose outcome is decided by where the drone flies (the course cases) is judged on the checks
above up to the phase where the plants part, and the rest is reported.
"""
import argparse
import csv
import gzip
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "onboard"))

LINE = re.compile(r"^\s*(?:\[[a-z_]+-\d+\]\s+)?(\d+\.\d{3}) (\S+)\s+(.*?)\s*$")
DECISIVE = ("engage", "liftoff", "KILL", "handback", "map_init", "start_pose", "map_fixes", "logging_started",
            "logging_stopped", "fault", "FAIL", "course_hold")
# cases whose outcome depends on where the drone flies: the baseline's fake FC does not move
# horizontally, the ROS simulator does
PLANT = ("course_gates12", "course_hold", "course_lost_land", "handback_reengage_course", "kill_course")


def events(path):
    """[(t, kind, detail)] from a console: the logger's echo of events.txt's lines."""
    out = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LINE.match(re.sub(r"\x1b\[[0-9;]*m", "", line.rstrip("\n")))
            if m:
                out.append((float(m.group(1)), m.group(2), m.group(3)))
    return out


def base_events(base):
    """The baseline's events: its `event` topic (every event of the session, whatever the console
    showed), else its console."""
    path = os.path.join(base, "event.csv.gz")
    if not os.path.exists(path):
        return events(base + ".console.txt")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        next(rows)
        return [(int(r[0]) * 1e-9, r[2], r[3]) for r in rows]


def _shape(reason):
    """A reason with its measured numbers masked: `telemetry stalled 0.51 s` and `... 0.50 s` are
    the same reason (a wall-clock run does not measure the same hundredth)."""
    return re.sub(r"-?\d+(\.\d+)?", "#", reason) if isinstance(reason, str) else reason


def phases(ev):
    return [(t, d.split("  (")[0]) for t, k, d in ev if k == "phase" and d.split("  (")[0] not in ("STOPPED", "SETUP")]


def last_verdict(ev):
    """The verdict as the last PREFLIGHT pass left it: [(name, status)] in the checks' order. A
    pass reports a check only when its result changed, so the state is every check's newest line."""
    state = {}
    for _, k, d in ev:
        if k == "check":
            status, rest = d.split(" ", 1)
            state[rest.split(":")[0]] = status
    return list(state.items())


def ros_topics(case_dir):
    """{topic: fields} over the runs' flight.aigplog files."""
    from topic_log import iter_records
    out = {}
    runs = os.path.join(case_dir, "runs")
    for run in sorted(os.listdir(runs)) if os.path.isdir(runs) else []:
        path = os.path.join(runs, run, "flight.aigplog")
        if not os.path.exists(path):
            continue
        for r in iter_records(path, on_truncated="stop"):
            if r["type"] == "data" and r["topic"] not in out:
                out[r["topic"]] = list(r["fields"])
    return out


def ros_flights(case_dir):
    runs = os.path.join(case_dir, "runs")
    out = []
    for run in sorted(os.listdir(runs)) if os.path.isdir(runs) else []:
        p = os.path.join(runs, run, "meta.json")
        if os.path.exists(p):
            out.append(json.load(open(p, encoding="utf-8")))
    return out


def base_topics(base):
    out = {}
    for name in sorted(os.listdir(base)):
        if name.endswith(".csv.gz") and not name.startswith("step_"):
            with gzip.open(os.path.join(base, name), "rt", encoding="utf-8", newline="") as f:
                out[name[:-7]] = next(csv.reader(f))[2:]
    return out


def compare(case_dir, case, baseline=None, out=print, plant=None):
    base = baseline or os.path.join(REPO, "regression", "baseline", case)
    ev_r = events(os.path.join(case_dir, "console.txt"))
    ev_b = base_events(base)
    plant = case in PLANT if plant is None else plant
    rows = []            # (check, verdict, note)

    def row(name, same, note="", soft=False):
        rows.append((name, "SAME" if same else ("plant" if soft else "DIFF"), note))

    ph_r, ph_b = [p for _, p in phases(ev_r)], [p for _, p in phases(ev_b)]
    n = 0
    while n < min(len(ph_r), len(ph_b)) and ph_r[n] == ph_b[n]:
        n += 1
    same = ph_r == ph_b
    # the plants part once the drone is on the course: from COURSE on a difference is the plant's
    soft = plant and not same and "COURSE" in ph_b[:n + 1]
    row("phases", same, "" if same else f"ros {' '.join(ph_r[max(0, n - 1):])} | baseline {' '.join(ph_b[max(0, n - 1):])}", soft)

    v_r, v_b = last_verdict(ev_r), last_verdict(ev_b)
    diff = [f"{a[0]}: {a[1]} vs {b[1]}" for a, b in zip(v_r, v_b) if a != b]
    if [a[0] for a in v_r] != [b[0] for b in v_b]:
        diff.append(f"checks differ: ros-only {sorted(set(a[0] for a in v_r) - set(b[0] for b in v_b))}, "
                    f"baseline-only {sorted(set(b[0] for b in v_b) - set(a[0] for a in v_r))}")
    row("verdict", not diff, f"{len(v_r)} checks" if not diff else "; ".join(diff))

    def count(ev, kind):
        return sum(1 for _, k, _ in ev if k == kind)
    diff = [f"{k} {count(ev_r, k)} vs {count(ev_b, k)}" for k in DECISIVE if count(ev_r, k) != count(ev_b, k)]
    row("events", not diff, ", ".join(f"{k} {count(ev_r, k)}" for k in DECISIVE if count(ev_r, k)) if not diff else "; ".join(diff),
        plant and bool(diff))

    fl_r = ros_flights(case_dir)
    fl_b = json.load(open(os.path.join(base, "flights.json"), encoding="utf-8")) if os.path.exists(os.path.join(base, "flights.json")) else []
    diff = []
    if len(fl_r) != len(fl_b):
        diff.append(f"{len(fl_r)} closed runs vs {len(fl_b)}")
    for i, (a, b) in enumerate(zip(fl_r, fl_b)):
        for k in ("engaged", "handback", "killed", "end_reason", "land_reason"):
            if _shape(a.get(k)) != _shape(b.get(k)):
                diff.append(f"run {i + 1} {k}: {a.get(k)!r} vs {b.get(k)!r}")
    row("flight", not diff, f"{len(fl_r)} run(s)" if not diff else "; ".join(diff), plant and bool(diff) and len(fl_r) == len(fl_b))

    t_r, t_b = ros_topics(case_dir), base_topics(base)
    diff = [f"{t}: not logged" for t in t_b if t not in t_r and fl_b] + \
           [f"{t}: fields differ" for t in t_b if t in t_r and t_r[t] != t_b[t]]
    row("schema", not diff, f"{len(t_r)} topics" if not diff else "; ".join(diff),
        plant and all("not logged" in d for d in diff) and bool(diff))

    def durations(ev):
        ph = phases(ev)
        return [(p, (ph[i + 1][0] - t) if i + 1 < len(ph) else 0.0) for i, (t, p) in enumerate(ph)]
    d_r, d_b = durations(ev_r), durations(ev_b)
    timing = "  ".join(f"{p} {a:.1f}/{b:.1f}" for (p, a), (q, b) in zip(d_r, d_b) if p == q and p not in ("PREFLIGHT", "DONE"))
    rows.append(("timing", "info", "s in each phase, ros/baseline: " + timing))

    out(f"{case}:")
    for name, verdict, note in rows:
        out(f"  {name:8s} {verdict:5s} {note}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case_dir", help="what tools/ros2/fly.py wrote for the case")
    ap.add_argument("--case", required=True, help="the regression case (tools/replay/cases.yaml)")
    ap.add_argument("--baseline", help="the reference directory (default regression/baseline/<case>)")
    a = ap.parse_args(argv)
    rows = compare(a.case_dir, a.case, a.baseline)
    return 1 if any(v == "DIFF" for _, v, _ in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
