"""A pulled flight's directory and the facts the review tools read from it (`tools/video/flight_detections.py`,
`tools/traj/plot_flight.py`): which run, which drone, the course and the se3 table it flew, its phases, the pad's camera tilt.

    import flight_run
    runs = flight_run.find_all(["legolas/latest:4"])     # or a run directory, DRONE/NNNN, DRONE/latest
    info = flight_run.load(runs[0])

A RUN is a run directory, or under the pulled runs' root: DRONE/NNNN (the NNNN_auto folder first), DRONE/latest (the newest
NNNN_auto with a csv/ folder) or DRONE/latest:N (the N newest, oldest first). The root: --flightlogs, else local.yaml's
`flightlogs:`, else ~/Documents/AI Grand Prix/flightlogs, where `./sync-drone.sh DRONE pull` puts runs without the key.
"""
import json
import math
import os
import re

import localcfg

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SE3_RE = re.compile(r"course: se3 on \S*?/courses/([^/\s]+)/(\S+?\.csv): ([\d.]+) s, ([\d.]+) m")
TILT_RE = re.compile(r"->\s*([+-]?\d+(?:\.\d+)?)\s*deg")
FENCE_RE = re.compile(r"N (-?[\d.]+)\.\.(-?[\d.]+) m, E (-?[\d.]+)\.\.(-?[\d.]+) m, ([\d.]+) m up")


def root(flightlogs=None):
    """The pulled runs' root (sync-drone.sh's own rule: --flightlogs, local.yaml, then its default)."""
    d = localcfg.flightlogs(flightlogs, required=False)
    return d if d else os.path.join(localcfg.home(), "Documents", "AI Grand Prix", "flightlogs")


def _numbered(drone_dir):
    out = []
    for name in os.listdir(drone_dir):
        m = re.match(r"(\d{4})_(\w+)$", name)
        if m and os.path.isdir(os.path.join(drone_dir, name)):
            out.append((int(m.group(1)), m.group(2), name))
    return sorted(out)


def find_all(specs, flightlogs=None):
    """Every run the specs name, as absolute directories, in the order given (latest:N oldest first)."""
    out = []
    for spec in specs:
        if os.path.isdir(spec):
            out.append(os.path.abspath(spec))
            continue
        drone, _, which = spec.replace("\\", "/").partition("/")
        base = os.path.join(root(flightlogs), drone)
        if not which or not os.path.isdir(base):
            raise SystemExit(f"flight_run: {spec!r} is not a run directory, and {base} holds no runs "
                             "(give a directory, DRONE/NNNN or DRONE/latest[:N]; --flightlogs DIR for another root)")
        runs = _numbered(base)
        m = re.match(r"latest(?::(\d+))?$", which)
        if m:
            auto = [r for r in runs if r[1] == "auto" and os.path.isdir(os.path.join(base, r[2], "csv"))]
            n = int(m.group(1) or 1)
            if not auto:
                raise SystemExit(f"flight_run: no NNNN_auto run with a csv/ folder under {base}")
            out += [os.path.join(base, r[2]) for r in auto[-n:]]
            continue
        m = re.match(r"(\d+)(?:_(\w+))?$", which)
        if not m:
            raise SystemExit(f"flight_run: {spec!r}: not DRONE/NNNN, DRONE/NNNN_kind or DRONE/latest[:N]")
        hit = [r for r in runs if r[0] == int(m.group(1)) and (m.group(2) is None or r[1] == m.group(2))]
        hit.sort(key=lambda r: r[1] != "auto")
        if not hit:
            raise SystemExit(f"flight_run: no run {which} under {base}")
        out.append(os.path.join(base, hit[0][2]))
    return out


def _events(run):
    import pandas as pd
    p = os.path.join(run, "csv", "event.csv")
    if not os.path.isfile(p):
        raise SystemExit(f"flight_run: {p} is missing: `./sync-drone.sh DRONE export` writes csv/ from flight.aigplog")
    return pd.read_csv(p)


def load(run):
    """What the run flew, from its own files: dict(run, drone, number, label, course, table, table_path, se3_s, se3_m, phases,
    t_course, t_land, t_takeoff, t_end, tilt_deg, tilt_file_deg, tilt_source, fence, land_reason, events)."""
    ev = _events(run)
    det = ev[ev.kind != "frame_decision"]
    text = "\n".join(det.detail.astype(str))
    meta, bundle = {}, {}
    for name, dst in (("meta.json", meta), ("bundle.json", bundle)):
        try:
            with open(os.path.join(run, name), encoding="utf-8") as f:
                dst.update(json.load(f))
        except (OSError, ValueError):
            pass
    argv = meta.get("argv") or []
    drones = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--drone"]
    drone = drones[-1] if drones else os.path.basename(os.path.dirname(os.path.abspath(run)))
    name = os.path.basename(os.path.abspath(run).rstrip("/\\"))
    number = name.split("_")[0]
    course = table = None
    se3_s = se3_m = None
    m = SE3_RE.search(text)
    if m:
        course, table, se3_s, se3_m = m.group(1), m.group(2), float(m.group(3)), float(m.group(4))
    else:                                      # no COURSE flown: the run file the bundle recorded
        content = ((bundle.get("run") or {}).get("file") or {}).get("content") or ""
        c = re.search(r"^course:\s*([^\s#]+)", content, re.M)
        t = re.search(r"^course_se3_table:\s*([^\s#]+)", content, re.M)
        course = c.group(1) if c else None
        table = os.path.basename(t.group(1)) if t else None
    table_path = os.path.join(REPO, "courses", course, table) if course and table else None
    ph = ev[ev.kind == "phase"]
    phases = [(float(t), str(d).split()[0], str(d)) for t, d in zip(ph.t_mono_s, ph.detail)]
    first = lambda names, after=-1e18: next((t for t, n, _ in phases if n in names and t > after), None)
    t_course = first(("COURSE",))
    t_takeoff = first(("TAKEOFF",))
    t_land = first(("LAND",), t_course if t_course is not None else -1e18)
    t_end = first(("SETTLE", "WAIT_DISARM", "WAIT_CLOSE"), t_land if t_land is not None else -1e18)
    land_reason = next((d for t, n, d in phases if n == "LAND"), "")
    rad = ((bundle.get("vision") or {}).get("detector") or {}).get("camera_tilt_rad")
    tilt_file = math.degrees(float(rad)) if rad is not None else 0.0
    tilt, src = tilt_file, "the bundle's file tilt (no camera_pitch event)"
    for d in ev[ev.kind == "camera_pitch"].detail.astype(str):
        mt = TILT_RE.search(d)
        if mt:
            tilt, src = float(mt.group(1)), "measured on the pad (camera_pitch event)"
    fm = FENCE_RE.search(text)
    tag = re.search(r"(lap\d+|hover)", table or "") if table else None
    label = f"{drone} {number}" + (f" {tag.group(1)}" if tag else "")
    return dict(run=os.path.abspath(run), drone=drone, number=number, label=label, course=course, table=table, table_path=table_path,
                se3_s=se3_s, se3_m=se3_m, phases=phases, t_course=t_course, t_land=t_land, t_takeoff=t_takeoff, t_end=t_end,
                tilt_deg=tilt, tilt_file_deg=tilt_file, tilt_source=src, fence=[float(x) for x in fm.groups()] if fm else None,
                land_reason=land_reason, events=ev, bundle=bundle)


def course_map(course):
    """The course's map as the repository holds it (the file courses/NAME/course.json names: PQ1's stays in flight_client/):
    {label: (centre NED, through axis)} per opening, the first lap's."""
    with open(os.path.join(REPO, "courses", course, "course.json"), encoding="utf-8") as f:
        p = os.path.join(REPO, json.load(f)["map"]["file"])
    with open(p, encoding="utf-8") as f:
        cmap = json.load(f)
    out = {}
    for g in cmap["gates"]:
        out.setdefault(str(g["lap_gate"]), (g["opening_centre_ned"], g["through_axis_ned"]))
    return out
