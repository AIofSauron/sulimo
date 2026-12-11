#!/usr/bin/env python3
"""look_eval.py -- a recorded LOOK (the drone outside the cage, pointed at the course, before any flight) through EVERY detector mode, on
this machine: does each mode keep up on the venue's own frames, and what does it see? ADVISORY: it changes nothing, and the mode that
flies is still the run file's / the launch's detector_mode.

    python3 tools/look_eval.py run ~/flightlogs/NNNN_look --drone gollum                 on the Orin at 25 W, nothing else running
    python3 tools/look_eval.py sheet ~/look_eval/NNNN_look                                the contact sheet (where pandas + the renderer run)

`run`, for each mode (ml_gsc, v3_gsc, v3, ml, v1pv2_gsc; --modes):
  1. TIMING: mode_probe (the C++ self-check, as `preflight_day_one.py --all-modes` times it: the primary and GSC concurrently, frames
     presented at 30 fps, newest wins) on a clip cut from the look (tools/ros2/probe_clip.py: --clip-frames pictures and the look's
     own estimator pose for GSC; --clip-first: auto = the window where the live detector saw the most, else probe_clip's own choice).
     -> primary latency p50 / p99, kept up at 30 fps, GSC latency, GSC solved / s, the detector processes' CPU, the primary's
     survivors per frame (ml_gsc / ml: the main net's instances past its threshold, what the CPU DCC stage works on; V3 / V1pV2: its
     candidates).
  2. WHAT IT SEES: the look replayed through the mode's real graph (look.launch.py replay:=: the bench-replay path, log_replay_node
     and the recording's camera.mkv at real time, the estimator seeded as live, no FC, no fusion) -> look_rows.jsonl of the replay:
     sightings per detector frame, frames with a sighting, the range histogram (ranged / bearing / GSC), the graph's own latency
     (camera stamp -> rows received) and the frames it processed of those presented.
  It prints one table, writes OUT/look_eval.json (`rows`, `text`), and makes the contact sheet (`sheet`) when it can.

`sheet`: tools/video/render_published.py (real mode, --still-keys; no new renderer) on up to --tiles frames chosen evenly among
those where any mode published a row: left the V3 rows (v3_gsc's replay, else v3's), right the main net's (ml_gsc's), each row drawn
as its published pose reprojected through the bundle's lens (tools/replay/v3_works_bar.py project8; the bench rows carry no
corners). NO FUSION RUNS IN A LOOK (no course pose), so there is no "fusion-used" subset: every published primary row is drawn. GSC's
rows have no corners and are not drawn (the table counts them). 360p tiles, OUT/sheet/sheet_NN.jpg.

A look recorded WITHOUT the FC (`look.launch.py fc:=none`, the laptop rehearsal): its log has no FC records and no est records (no IMU,
so the estimator published no /est/state). Each step says what it can do with that, plainly, and does it: the clip is cut with an all-NaN
pose (probe_clip --no-est-ok: no attitude, as that graph ran), V3 and ml are timed on it (no GSC; v3: no upright prior, no level frame, as live);
ml_gsc, v3_gsc and v1pv2_gsc are NOT timed (GSC would abstain on every frame, so its cost and the primary's beside it would be understated) and their
row says why; every mode is still replayed (look.launch.py replays camera.mkv alone: no FC source, GSC abstains as it did live).

Stand-ins (`--standins FILE`, e.g. tools/replay/preflight_standins.yaml): only for a recording that is NOT a look of this drone (the
laptop smoke test on the bundled 0200 excerpt): its `tilt` block's literal camera tilt and table go into the generated run file, and
the recording's drone (meta.json) and its calibration tilt are CHECKED against the file. Never derived. A real look needs none.

Offline tooling (Python): the detectors, the probe and the graph are C++. It reads no environment variable and sets none.
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))
sys.path.insert(0, os.path.join(REPO, "onboard"))
sys.path.insert(0, os.path.join(REPO, "ros2_ws", "src", "aigp_nodes", "launch"))

import preflight_day_one as pf  # noqa: E402

ALL_MODES = ("ml_gsc", "v3_gsc", "v3", "ml", "v1pv2_gsc")      # ml and v1pv2_gsc since 2026-12-06 (Neel)
PRIMARY = {"ml_gsc": "main net", "v3_gsc": "V3", "v3": "V3", "ml": "main net", "v1pv2_gsc": "V1pV2"}
RANGE_BINS = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 14.0, 20.0, math.inf)     # m; 14 / 20 m: past them a gate's normal / its fix is not used
CLIP_FRAMES = 300
COLUMNS = ("mode", "primary latency p50/p99 ms", "kept up 30 fps", "GSC p50/p99 ms", "CPU cores", "survivors/frame p50/p99/max",
           "sightings/frame", "frames seen", "graph lat p50/p99 ms", "graph kept", "verdict")


# ------------------------------------------------------------------------------------------------ pure parts (tested) ----
NO_EST_WHY = ("not timed: the look has no estimator state (recorded without the FC, fc:=none): GSC would abstain on every frame "
              "(no attitude), so its cost and the primary's beside it would be understated; time it on a look recorded with the FC")


def recording_records(look_dir):
    """what the look's flight.aigplog carries: dict(fc: any FC record (fc_*), est: any estimator record). A look recorded with fc:=none
    has neither (no IMU: the estimator publishes nothing)."""
    from topic_log import iter_records
    fc = est = False
    for r in iter_records(os.path.join(look_dir, "flight.aigplog"), on_truncated="stop"):
        if r["type"] != "data":
            continue
        fc = fc or r["topic"].startswith("fc_")
        est = est or r["topic"] == "est"
        if fc and est:
            break
    return dict(fc=fc, est=est)


def recording_notes(rec):
    """the plain words for a look without FC / estimator records (empty for a look with both)"""
    out = []
    if not rec.get("fc"):
        out.append("this look has NO FC records (recorded with fc:=none): its replays play camera.mkv alone, with no FC source and no IMU")
    if not rec.get("est"):
        out.append("this look has NO estimator records (no /est/state: no IMU): the clip's pose is all NaN; V3 is timed without an attitude, "
                   "as that graph ran; ml_gsc, v3_gsc and v1pv2_gsc are not timed (GSC would abstain on every frame); in every replay GSC abstains")
    return out


def range_bin_labels():
    out = []
    for lo, hi in zip(RANGE_BINS[:-1], RANGE_BINS[1:]):
        out.append(f"{lo:g}-{hi:g} m" if hi != math.inf else f">={lo:g} m")
    return out


def _bin(r):
    for i, (lo, hi) in enumerate(zip(RANGE_BINS[:-1], RANGE_BINS[1:])):
        if lo <= r < hi:
            return i
    return None


def _q(v, p):
    v = sorted(x for x in v if isinstance(x, (int, float)) and x == x)
    if not v:
        return None
    return v[min(len(v) - 1, int(p / 100.0 * (len(v) - 1) + 0.5))]


def _r(x, nd=1):
    return None if x is None or not isinstance(x, (int, float)) or x != x else round(float(x), nd)


def read_rows(path):
    """(meta, arrays) of a look_rows.jsonl (look_node): one dict per /vision/sightings array"""
    meta, arrays = {}, []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            d = json.loads(ln)
            if "meta" in d:
                meta = d["meta"]
            else:
                arrays.append(d)
    return meta, arrays


def rows_summary(arrays, camera_frames=None):
    """what a mode saw, from its replay's look_rows.jsonl arrays. Pure and rounded: the same arrays give the same dict."""
    prim = [a for a in arrays if not a.get("gsc")]
    gsc = [a for a in arrays if a.get("gsc")]
    n = len(prim)
    per = [len(a["s"]) for a in prim]
    hist = {k: [0] * (len(RANGE_BINS) - 1) for k in ("ranged", "bearing", "gsc")}
    for a in prim:
        for s in a["s"]:
            b = _bin(s["range"]) if s.get("range") is not None else None
            if b is not None:
                hist["ranged" if s["rt"] else "bearing"][b] += 1
    for a in gsc:
        for s in a["s"]:
            b = _bin(s["range"]) if s.get("range") is not None else None
            if b is not None:
                hist["gsc"][b] += 1
    lat = [a["lat_ms"] for a in prim if a.get("lat_ms") is not None]
    out = dict(detector_frames=n, camera_frames=camera_frames,
               processed_frac=_r(n / camera_frames, 3) if camera_frames else None,
               frames_with_sighting=sum(1 for x in per if x), sightings=sum(per),
               ranged_sightings=sum(1 for a in prim for s in a["s"] if s["rt"]),
               sightings_per_frame_mean=_r(sum(per) / n, 3) if n else None, sightings_per_frame_max=max(per) if per else None,
               gsc_frames=len(gsc), gsc_rows=sum(len(a["s"]) for a in gsc),
               graph_latency_ms=[_r(_q(lat, 50)), _r(_q(lat, 99))],
               range_bins=range_bin_labels(), range_hist=hist,
               methods=dict(sorted(_count(s["method"] for a in prim for s in a["s"]).items())))
    return out


def _count(xs):
    d = {}
    for x in xs:
        d[x] = d.get(x, 0) + 1
    return d


def survivors(verdict):
    """the primary's per-frame instance count from a mode_probe verdict (main: the main net's survivors; V3: its candidates)"""
    st = ((verdict or {}).get("measurements") or {}).get("main", {}).get("instances") if isinstance(verdict, dict) else None
    if not isinstance(st, dict):
        return [None, None, None]
    return [_r(st.get("p50")), _r(st.get("p99")), _r(st.get("max"))]


def mode_entry(mode, verdict, arrays, camera_frames, why=None):
    """one mode's record: the timing row (preflight_day_one.mode_row, the --all-modes row) and what its replay saw"""
    row = pf.mode_row(mode, verdict, why)
    row["survivors_per_frame"] = survivors(verdict)
    row["survivors_are"] = "main-net instances past threshold (the CPU DCC stage's work)" if mode in ("ml_gsc", "ml") else f"{PRIMARY[mode]} candidates"
    row["seen"] = rows_summary(arrays, camera_frames) if arrays is not None else None
    return row


def _cell(v):
    return pf._cell(v)


def table_text(entries):
    cells = [list(COLUMNS)]
    for e in entries:
        s = e.get("seen") or {}
        kept = "-" if e["kept_up_frac"] is None else f"{100 * e['kept_up_frac']:.1f} %"
        gk = "-" if s.get("processed_frac") is None else f"{100 * s['processed_frac']:.1f} %"
        seen = "-" if not s else f"{s['frames_with_sighting']}/{s['detector_frames']}"
        spf = "-" if s.get("sightings_per_frame_mean") is None else f"{s['sightings_per_frame_mean']:g} (max {s['sightings_per_frame_max']})"
        cells.append([e["mode"], _cell(e["primary_latency_ms"]), kept, _cell(e["gsc_latency_ms"]) if e["mode"] not in pf.NO_GSC_MODES else "n/a",
                      _cell(e["cpu_cores"]), _cell(e["survivors_per_frame"]), spf, seen,
                      _cell(s.get("graph_latency_ms")) if s else "-", gk, e["verdict"][:70]])
    w = [max(len(c[i]) for c in cells) for i in range(len(COLUMNS))]
    lines = ["  ".join(c[i].ljust(w[i]) for i in range(len(c))).rstrip() for c in cells]
    lines.insert(1, "  ".join("-" * x for x in w))
    hist = ["", "range histogram of the published rows (m: " + ", ".join(range_bin_labels()) + "):"]
    for e in entries:
        s = e.get("seen")
        if s:
            h = s["range_hist"]
            hist.append(f"  {e['mode']:<9} ranged {h['ranged']}  bearing {h['bearing']}" + (f"  GSC {h['gsc']}" if e["mode"] not in pf.NO_GSC_MODES else ""))
    return "\n".join(lines + hist)


def report(entries, label, look_dir, clip, recording=None):
    """look_eval.json's body. Pure: sorted keys and rounded numbers, so the same inputs give the same bytes. `recording`:
    recording_records() of the look (None: not known), its notes added to the text."""
    notes = recording_notes(recording) if recording is not None else []
    text = table_text(entries) + "".join("\nNOTE: " + n for n in notes)
    return dict(advisory=True, label=label, look=look_dir, clip=clip, camera_hz=pf.TIMING_HZ, recording=recording, notes=notes,
                flown_mode_is="the run file's / the launch's detector_mode (default ml_gsc); this table changes nothing",
                fusion="none: a look has no course pose, so no row is fused (every published primary row is what is counted and drawn)",
                modes=[e["mode"] for e in entries], rows=entries, text=text)


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True) + "\n"


def run_file_text(drone, profile, runs_dir, sub=None, fc_dump=None, ros_domain=None):
    """the run file every mode's bundle is made from: the drone and its flight profile, the runs dir, and `sub`, the camera tilt the
    detectors are told when it is not the profile's (look_tilt; --standins: pinned, for a recording that is not this drone's look). The mode is typed (detector_mode:=), never written here.
    `ros_domain` (--ros-domain): the replays' ROS domain (the run file's ros: domain_id), so they share no graph with another one
    running on this machine; None: the profile's."""
    lines = ["# tools/look_eval.py: the flight profile the look is judged with (never flown from here)", f"drone: {drone}",
             f"profile: {profile}", "console: all", f"runs_dir: {runs_dir}"]
    if fc_dump:
        lines.append(f"fc_dump: {fc_dump}")
    if sub:
        lines += [f"camera_tilt_planned_deg: {sub['planned']:g}", f"course_se3_table: {sub['table']}", "params:",
                  f"  DET_CAMERA_TILT_DEG: {sub['tilt']:g}"]
    if ros_domain is not None:
        lines += ["ros:", f"  domain_id: {int(ros_domain)}"]
    return "\n".join(lines) + "\n"


def look_tilt(look_dir, given):
    """the camera tilt (deg up) the look is judged at, as run_file_text's `sub`: --camera-tilt-deg, else the tilt the look itself was
    recorded with (its bundle.json), else None (the profile's: course is planned for 25)"""
    from seqlib import tilt_tables
    p = os.path.join(look_dir, "bundle.json")
    if given is None and os.path.isfile(p):
        given = (json.load(open(p, encoding="utf-8")).get("camera_tilt") or {}).get("planned_deg")
    if given is None:
        return None
    planned, table = tilt_tables.resolve(given, None)      # the profile's table is another tilt's: the bundle refuses the pair
    return dict(planned=planned, table=table, tilt=planned)


def standins_for(path, look_dir):
    """the literal tilt stand-ins of FILE for a recording that is not a look of this drone; CHECKED, never derived"""
    import yaml
    pin = yaml.safe_load(open(path, encoding="utf-8"))
    meta = json.load(open(os.path.join(look_dir, "meta.json"), encoding="utf-8"))
    drone = (meta.get("args") or {}).get("drone")
    recorded_tilt = (meta.get("camera_pitch") or {}).get("file_deg")
    tilt = float(recorded_tilt if recorded_tilt is not None else
                 json.load(open(os.path.join(REPO, "calibration", drone, "camera_intrinsics.json"), encoding="utf-8"))["camera_tilt_deg"])
    if (drone, tilt) != (pin["excerpt_drone"], float(pin["excerpt_camera_tilt_deg"])):
        raise SystemExit(f"look_eval: {path} pins {pin['excerpt_drone']} at {pin['excerpt_camera_tilt_deg']} deg; the recording is {drone} "
                         f"at {tilt} deg: these stand-ins are not for it")
    t = pin["tilt"]
    return dict(planned=float(t["camera_tilt_planned_deg"]), table=str(t["course_se3_table"]), tilt=float(t["DET_CAMERA_TILT_DEG"]),
                drone=drone, file=path)


def clip_first(look_dir, frames):
    """auto clip window: where the LIVE detector (the look's own look_rows.jsonl) saw the most frames; None: probe_clip decides"""
    p = os.path.join(look_dir, "look_rows.jsonl")
    if not os.path.isfile(p):
        return None
    import look_plan
    ff = look_plan.first_frame(look_dir)
    _, arrays = read_rows(p)
    seen = sorted({a["cam_frame"] - ff for a in arrays if not a.get("gsc") and a["s"] and a["cam_frame"] >= 0})
    if not seen:
        return None
    best, k0 = -1, 0
    for s in seen:
        n = sum(1 for k in seen if s <= k < s + frames)
        if n > best:
            best, k0 = n, s
    return k0


# ------------------------------------------------------------------------------------------------ run ----
def ros(args, body):
    return ["bash", "-c", f"source {args.ros_setup} && source {args.ws_setup} && {body}"]


def sh(cmd, log, timeout):
    with open(log, "w", encoding="utf-8") as f:
        try:
            return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, cwd=REPO).returncode
        except subprocess.TimeoutExpired:
            return None


def n_frames(mkv):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
                          "-of", "csv=p=0", mkv], capture_output=True, text=True, check=True).stdout.strip()
    return int(out)


def cmd_run(a):
    miss = [p for p in ("ffmpeg", "ffprobe") if not shutil.which(p)]    # the clip and the frame count need them (preflight row "programs")
    if miss:
        raise SystemExit(f"look_eval run: {' and '.join(miss)} not installed: sudo apt install ffmpeg (needs internet)")
    look = os.path.abspath(os.path.expanduser(a.look))
    import look_plan
    look_plan.check_recording(look)
    out = os.path.abspath(os.path.expanduser(a.out or os.path.join("~", "look_eval", os.path.basename(look))))
    os.makedirs(out, exist_ok=True)
    a.ws_setup = a.ws_setup or os.path.join(REPO, "ros2_ws", "install", "setup.bash")
    pa = argparse.Namespace(ros_setup=a.ros_setup, ws_setup=a.ws_setup, probe_green_sms=a.probe_green_sms, laptop=True)
    sub = standins_for(a.standins, look) if a.standins else look_tilt(look, a.camera_tilt_deg)
    if not a.standins:
        print("look_eval: the detectors are told the camera is " + (f"{sub['tilt']:g} deg up" if sub else
              f"tilted as the profile {a.profile} says (no tilt recorded with the look, no --camera-tilt-deg)"), flush=True)
    else:
        print(f"look_eval: STAND-INS from {sub['file']} (the recording is {sub['drone']}'s, not a look of this drone): camera tilt "
              f"{sub['tilt']:g} deg, planned {sub['planned']:g} with {sub['table']}", flush=True)
    rec = recording_records(look)
    for n in recording_notes(rec):
        print(f"look_eval: {n}", flush=True)
    # the clip mode_probe times on: the look's own frames and its estimator pose (none: an all-NaN pose, said above)
    clip = os.path.join(out, "clip", "look_clip.mkv")
    first = a.clip_first if a.clip_first != "auto" else clip_first(look, a.clip_frames)
    rc = sh([sys.executable, "-s", os.path.join(REPO, "tools", "ros2", "probe_clip.py"), look, clip, "--frames", str(a.clip_frames),
             "--first", "auto" if first is None else str(first)] + ([] if rec["est"] else ["--no-est-ok"]), os.path.join(out, "clip.log"), 600)
    clip_ok = rc == 0 and os.path.isfile(clip + ".pose.csv")
    print(f"look_eval: clip {'made' if clip_ok else 'NOT made (see ' + os.path.join(out, 'clip.log') + ')'}: {clip} "
          f"({a.clip_frames} frames from {first if first is not None else 'probe_clip auto'})", flush=True)
    total = n_frames(os.path.join(look, "camera.mkv"))
    entries = []
    for mode in a.modes.split(","):
        if mode not in ALL_MODES:
            raise SystemExit(f"look_eval: mode {mode}: {', '.join(ALL_MODES)}")
        d = os.path.join(out, mode)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        runs = os.path.join(d, "runs")
        rf = os.path.join(d, "run.yaml")
        open(rf, "w", encoding="utf-8", newline="\n").write(run_file_text(a.drone, a.profile, runs, sub, a.fc_dump, a.ros_domain))
        # 1. timing
        verdict, why = None, None
        bpath, vpath = os.path.join(d, "bundle.json"), os.path.join(d, "verdict.json")
        rc = sh([sys.executable, "-s", os.path.join(REPO, "tools", "ros2", "bundle.py"), "--run", rf, "--launch", "drone", "--set",
                 f"detector_mode={mode}", "--out", bpath], os.path.join(d, "bundle.log"), 180)
        if rc != 0:
            why = "the bundle could not be made: " + open(os.path.join(d, "bundle.log"), encoding="utf-8").read()[-300:].strip()
        elif not clip_ok:
            why = "no clip of the look (clip.log)"
        elif mode not in pf.NO_GSC_MODES and not rec["est"]:
            why = NO_EST_WHY
        else:
            bundle = json.load(open(bpath, encoding="utf-8"))
            print(f"look_eval: {mode}: mode_probe on the look's clip at {pf.TIMING_HZ:g} fps", flush=True)
            cmd = " ".join(f"'{c}'" for c in pf.mode_probe_cmd(pa, mode, bpath, bundle, vpath, d, clip=clip))
            rc = sh(ros(a, f"cd '{REPO}' && {cmd}"), os.path.join(d, "probe.log"), pf.PROBE_TIMEOUT_S + 60)
            try:
                verdict = json.load(open(vpath, encoding="utf-8"))
            except (OSError, ValueError):
                why = f"mode_probe exit {rc}: " + open(os.path.join(d, "probe.log"), encoding="utf-8", errors="replace").read()[-300:].strip()
        # 2. the replay through the mode's graph
        print(f"look_eval: {mode}: the look replayed through look.launch.py ({total} frames, real time)", flush=True)
        launch = (f"ros2 launch aigp_nodes look.launch.py run:='{rf}' detector_mode:={mode} probe:=false replay:='{look}' look_s:=0")
        rc = sh(ros(a, f"cd '{REPO}' && {launch}"), os.path.join(d, "replay.log"), int(total / 30.0) + 240)
        got = sorted(os.path.dirname(p) for p in __import__("glob").glob(os.path.join(runs, "*", "look_rows.jsonl")))
        arrays, cams = None, None
        if got:
            _, arrays = read_rows(os.path.join(got[-1], "look_rows.jsonl"))
            try:
                cams = (json.load(open(os.path.join(got[-1], "meta.json"), encoding="utf-8")).get("look") or {}).get("camera_frames")
            except (OSError, ValueError):
                pass
        else:
            why = (why + "; " if why else "") + f"the replay wrote no look_rows.jsonl (launch exit {rc}, {os.path.join(d, 'replay.log')})"
        e = mode_entry(mode, verdict, arrays, cams, why)
        e["replay_run"] = os.path.relpath(got[-1], out) if got else None      # relative: the eval folder moves to the laptop whole
        entries.append(e)
        print(f"look_eval: {mode}: {e['verdict']}", flush=True)
    rep = report(entries, a.label, look, dict(path=clip, frames=a.clip_frames, first=first), recording=rec)
    open(os.path.join(out, "look_eval.json"), "w", encoding="utf-8", newline="\n").write(dumps(rep))
    print(f"\nThe look, every mode, on this machine ({a.label}; ADVISORY -- the mode that flies is the run file's):\n{rep['text']}\n", flush=True)
    print(f"look_eval: {os.path.join(out, 'look_eval.json')}", flush=True)
    if not a.no_sheet:
        try:
            cmd_sheet(argparse.Namespace(out=out, tiles=a.tiles, look=None))
        except Exception as ex:   # noqa: BLE001 -- the renderer's own needs (pandas, pyarrow, fonts) may not be on the board
            print(f"look_eval: no contact sheet here ({ex.__class__.__name__}: {ex}); on the laptop: python3 tools/look_eval.py sheet {out}")
    return 0


# ------------------------------------------------------------------------------------------------ sheet ----
def pick_tiles(frames_by_mode, n):
    """up to n picture keys, evenly spread over the frames where any mode published a primary row (deterministic)"""
    keys = sorted(set().union(*[set(v) for v in frames_by_mode.values()])) if frames_by_mode else []
    if len(keys) <= n:
        return keys
    return sorted({keys[int(round(i * (len(keys) - 1) / (n - 1)))] for i in range(n)})


def cmd_sheet(a):
    import numpy as np
    import pandas as pd
    import cv2
    import look_plan
    sys.path.insert(0, os.path.join(REPO, "tools", "replay"))
    import v3_works_bar as wb
    from topic_log import iter_records
    out = os.path.abspath(os.path.expanduser(a.out))
    rep = json.load(open(os.path.join(out, "look_eval.json"), encoding="utf-8"))
    look = os.path.abspath(os.path.expanduser(a.look or rep["look"]))
    ff = look_plan.first_frame(look)
    if ff < 0:
        ff = int((json.load(open(os.path.join(look, "meta.json"), encoding="utf-8")).get("video") or {}).get("first_frame") or 0)
    # the recording's camera frame times and its estimator's roll / pitch (each row's "down", to draw it upright)
    cam_t, est = {}, []
    for r in iter_records(os.path.join(look, "flight.aigplog"), on_truncated="stop"):
        if r["type"] != "data":
            continue
        if r["topic"] == "camera_frame":
            cam_t[int(dict(zip(r["fields"], r["values"]))["frame"])] = r["timestamp_ns"] * 1e-9
        elif r["topic"] == "est":
            v = dict(zip(r["fields"], r["values"]))
            est.append((r["timestamp_ns"] * 1e-9, math.radians(v["roll_deg"]), math.radians(v["pitch_deg"])))
    et = np.array([e[0] for e in est]) if est else np.zeros(1)

    def down(k):
        if not est:
            return np.array([0.0, 0.0, 1.0])
        t = cam_t.get(k + ff, et[0])
        j = int(np.clip(np.searchsorted(et, t), 0, len(est) - 1))
        return wb.rwb(est[j][1], est[j][2], 0.0).T @ np.array([0.0, 0.0, 1.0])
    rows = {e["mode"]: e for e in rep["rows"]}
    left = "v3_gsc" if (rows.get("v3_gsc") or {}).get("replay_run") else "v3"
    cam_bundle = None
    for m in (left, "v3", "v3_gsc"):
        p = os.path.join(out, m, "bundle.json")
        if os.path.isfile(p):
            cam_bundle = p
            break
    if not cam_bundle:
        print("look_eval sheet: nothing drawn: run `v3` or `v3_gsc` to draw the rows (--modes; the sheet's left half is V3's, and the "
              "lens is its bundle's)")
        return
    Kc, dist, B, off = wb.det_cam(cam_bundle)
    frames_by_mode, dfs = {}, {}
    for m in (left, "ml_gsc"):
        run = (rows.get(m) or {}).get("replay_run")
        recs = []
        if run:
            _, arrays = read_rows(os.path.join(out, run, "look_rows.jsonl"))
            for arr in arrays:
                if arr.get("gsc") or arr["cam_frame"] < 0:
                    continue
                k = arr["cam_frame"] - ff
                for j, s in enumerate(arr["s"]):
                    nb = np.array(s["normal"], float) if (s["rt"] and s.get("normal")) else None
                    recs.append(dict(frame_id=k, out_rank=j, published=True, method=s["method"], range_trusted=bool(s["rt"]),
                                     uv8_tap=wb.project8(s["pos"], nb, down(k), Kc, dist, B, off), corners4=[float("nan")] * 8))
        dfs[m] = pd.DataFrame(recs, columns=["frame_id", "out_rank", "published", "method", "range_trusted", "uv8_tap", "corners4"])
        frames_by_mode[m] = set(int(k) for k in dfs[m].frame_id)
    keys = pick_tiles(frames_by_mode, a.tiles)
    if not keys:
        print("look_eval sheet: no mode published a row: nothing to draw")
        return
    wd = os.path.join(out, "sheet")
    shutil.rmtree(wd, ignore_errors=True)
    os.makedirs(wd)
    allk = sorted(k - ff for k in cam_t if k - ff >= 0)
    fr = pd.DataFrame(dict(frame_id=allk, t_cap_s=[cam_t[k + ff] for k in allk]))
    for m, name in ((left, "v3"), ("ml_gsc", "ml")):
        dfs[m].to_parquet(os.path.join(wd, f"{name}.parquet"), index=False)
        fr.to_parquet(os.path.join(wd, f"{name}.frames.parquet"), index=False)
    z = os.path.join(wd, "aux_empty.npz")
    e0 = np.zeros((0,))
    np.savez(z, frame_id=e0.astype(int), score=e0, t_cam=np.zeros((0, 3)), rel_sigma=e0, head_t=np.zeros((0, 3)), head_sig=np.zeros((0, 3)),
             head_R=np.zeros((0, 3, 3)), corners_tap=np.zeros((0, 8, 2)), flag=np.zeros((0, 8), bool))
    b = json.load(open(cam_bundle, encoding="utf-8"))
    drone = ((b.get("run") or {}).get("drone")) or (b.get("args") or {}).get("drone")
    cal = None
    for c in (os.path.join(REPO, "calibration", str(drone), "camera_intrinsics.json"),):
        if os.path.isfile(c):
            cal = c
    cmd = [sys.executable, os.path.join(REPO, "tools", "video", "render_published.py"), look, os.path.join(wd, "x.mp4"),
           "--v3", os.path.join(wd, "v3.parquet"), "--ml", os.path.join(wd, "ml.parquet"), "--aux-npz", z, "--tree", REPO,
           "--still-keys", ",".join(str(k) for k in keys), "--stills-prefix", os.path.join(wd, "st"),
           "--v3-title", f"V3 ({left})", "--ml-title", "main net (ml_gsc)",
           "--run-label", os.path.basename(look)] + (["--calibration", cal] if cal else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    open(os.path.join(wd, "render.log"), "w", encoding="utf-8").write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"render_published failed (see {os.path.join(wd, 'render.log')}): {(r.stderr or r.stdout)[-300:]}")
    tiles = [(os.path.join(wd, f"st_k{k}.png"), k) for k in keys if os.path.isfile(os.path.join(wd, f"st_k{k}.png"))]
    pages, per = [], 6
    for i in range(0, len(tiles), per):
        imgs = []
        for p, k in tiles[i:i + per]:
            im = cv2.imread(p)
            bar = np.full((24, im.shape[1], 3), 255, np.uint8)
            cap = f"camera.mkv frame {k}: V3 {int((dfs[left].frame_id == k).sum())} rows, main net {int((dfs['ml_gsc'].frame_id == k).sum())} rows"
            cv2.putText(bar, cap, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            imgs.append(np.vstack([bar, im]))
        h, w = imgs[0].shape[:2]
        while len(imgs) % 2:
            imgs.append(np.full((h, w, 3), 255, np.uint8))
        grid = np.vstack([np.hstack(imgs[j:j + 2]) for j in range(0, len(imgs), 2)])
        top = np.full((28, grid.shape[1], 3), 235, np.uint8)
        cv2.putText(top, f"LOOK ({rep['label']}): no fusion (no course pose) -- every published primary row, as its pose reprojected; "
                    "green ranged, purple bearing; GSC rows not drawn", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        grid = np.vstack([top, grid])
        p = os.path.join(wd, f"sheet_{len(pages) + 1:02d}.jpg")
        cv2.imwrite(p, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        pages.append(p)
    print(f"look_eval sheet: {len(tiles)} tiles (each 360p: left {left}'s V3 rows, right ml_gsc's main-net rows) -> {', '.join(pages)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run", help="every mode: timing on the look's clip, its replay through the mode's graph, the table, the sheet")
    r.add_argument("look", help="the recorded look (NNNN_look/: camera.mkv, flight.aigplog), or any run with them")
    r.add_argument("--drone", required=True)
    r.add_argument("--profile", default="course", help="the flight profile (default course)")
    r.add_argument("--modes", default=",".join(ALL_MODES))
    r.add_argument("--out", default=None, help="default ~/look_eval/<the look's folder name>")
    r.add_argument("--label", default="Orin", help="what machine this is, printed on the table and the sheet (e.g. 'Orin 25 W', 'laptop')")
    r.add_argument("--camera-tilt-deg", type=float, default=None, help="deg up: how the camera was mounted, what the detectors are told. "
                   "Default: the tilt the look was recorded with (its bundle.json; none there: the profile's, course: 25)")
    r.add_argument("--standins", default=None, help="ONLY for a recording that is not this drone's look (the laptop smoke test): "
                   "tools/replay/preflight_standins.yaml's literal camera tilt, checked against the recording")
    r.add_argument("--fc-dump", default=None, help="ONLY for a recording whose drone has no saved FC dump (the laptop smoke test, frodo): "
                   "a dump_all.txt for the bundle (a look reads nothing of it: no throttle path, no PREFLIGHT); a real look needs none")
    r.add_argument("--ros-domain", type=int, default=None, help="the replays' ROS domain (0..232; their run file's ros: domain_id), "
                   "apart from any other graph on this machine; default the profile's")
    r.add_argument("--clip-frames", type=int, default=CLIP_FRAMES)
    r.add_argument("--clip-first", default="auto")
    r.add_argument("--tiles", type=int, default=12)
    r.add_argument("--no-sheet", action="store_true")
    r.add_argument("--probe-green-sms", type=int, default=0, help="a LAPTOP imitating the Orin NX's 8 SMs only; 0 on the Orin")
    r.add_argument("--ros-setup", default="/opt/ros/humble/setup.bash")
    r.add_argument("--ws-setup", default=None, help="the built workspace's install/setup.bash (default ros2_ws/install/setup.bash here)")
    s = sp.add_parser("sheet", help="the contact sheet of an evaluated look (OUT of `run`)")
    s.add_argument("out")
    s.add_argument("--tiles", type=int, default=12)
    s.add_argument("--look", default=None, help="the look's folder here, when it is not where look_eval.json says (copied off the board)")
    a = ap.parse_args(argv)
    return cmd_run(a) if a.cmd == "run" else (cmd_sheet(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
