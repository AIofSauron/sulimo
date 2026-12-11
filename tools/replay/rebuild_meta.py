#!/usr/bin/env python3
"""Write the meta.json a run never got, from what the run itself still holds.

`start_sequence.close_run` writes meta.json when the run closes. A run that never closed (power
lost, the process killed, a file system that never flushed) has none: Gollum 0185's events.txt
stops at 245.7 s in a run of zero bytes, its camera.mkv is cut mid-cluster, and there is no
meta.json. Without `video.first_frame` nothing says which camera frame the video file begins
at, and a replay that assumes 0 feeds the detector every picture at the wrong time (0185: one
second early -- docs/testing/replay.md).

The file has close_run's shape. What each field is and where it came from is listed under
`_reconstructed`; a field the run cannot tell is null, not guessed.

  * video.first_frame   given (--first-frame), with the measurement behind it (--evidence):
                        it cannot be read off the run. `video_offset.py` measures it.
  * video.frames, bytes ffprobe's frame count, the file's size
  * video.t0_mono_s     camera frame first_frame's capture time: the camera_frame records
                        against the file's timestamps (median over every frame both have)
  * video.preroll_frames  the file's frames captured before the arm (logging_started)
  * verdict, engaged, have_baro, override_config, camera_pitch   parsed from events.txt
  * args                `start_sequence.py --print-config` on THIS tree with --config-args,
                        when given: evidence only as strong as "this tree resolves to what
                        flew" (docs/history/provenance.md checks exactly that for 0185)
  * log                 the flight.aigplog trailer if there is one, else counted records

    python3 tools/replay/rebuild_meta.py RUN --first-frame 30 --evidence "..." [--config-args "..."]
    ... --write        install it (refuses to replace a meta.json that is not empty)
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in ("onboard/msp", "onboard", "flight_client"):
    _q = os.path.join(REPO, _p)
    if _q not in sys.path:
        sys.path.insert(0, _q)

CLOCK_NOTE = "no RTC on the board: wall-clock times restart every boot; t_mono is real"


def file_pts(video):
    """Presentation time (s) of every frame the file decodes, in order."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "frame=best_effort_timestamp_time", "-of", "csv=p=0", video],
                         capture_output=True, text=True).stdout
    return [float(x.strip(",")) for x in out.split() if x.strip(",") not in ("", "N/A")]


def events(run):
    """(t, kind, detail) per line of events.txt; the zero bytes of an unflushed tail dropped."""
    raw = open(os.path.join(run, "events.txt"), "rb").read().replace(b"\0", b"").decode("utf-8", "replace")
    out = []
    for line in raw.splitlines():
        m = re.match(r"\s*([0-9.]+) (\S+)\s+(.*)$", line)
        if m:
            out.append((float(m.group(1)), m.group(2), m.group(3)))
    return out


def log_records(run):
    """(camera_frame stamps by frame number, per-topic counts, the trailer's stats or None)."""
    from topic_log import iter_records
    stamps, counts, stats, truncated = {}, {}, None, None
    for r in iter_records(os.path.join(run, "flight.aigplog"), on_truncated="stop"):
        if r["type"] == "stats":
            stats = r["stats"]
        elif r["type"] == "truncated":
            truncated = r
        elif r["type"] == "data":
            counts[r["topic"]] = counts.get(r["topic"], 0) + 1
            if r["topic"] == "camera_frame":
                v = dict(zip(r["fields"], r["values"]))
                stamps[int(v["frame"])] = r["timestamp_ns"] / 1e9
    return stamps, counts, stats, truncated


def build(run, first_frame, evidence, config_args=None):
    rec = {}                                   # field -> where it came from
    ev = events(run)
    stamps, counts, stats, truncated = log_records(run)

    # --- video
    video_path = os.path.join(run, "camera.mkv")
    video = None
    if os.path.exists(video_path):
        pts = file_pts(video_path)
        offs = sorted(stamps[k + first_frame] - p for k, p in enumerate(pts) if k + first_frame in stamps)
        t0 = offs[len(offs) // 2] if offs else None
        t_armed = next((t for t, k, _ in ev if k == "logging_started"), None)
        pre = sum(1 for p in pts if t0 is not None and t_armed is not None and t0 + p < t_armed)
        video = {"frames": len(pts), "preroll_frames": pre if t_armed is not None else None,
                 "first_frame": int(first_frame), "errors": None, "bytes": os.path.getsize(video_path),
                 "t0_mono_s": t0}
        rec["video.first_frame"] = f"given: {evidence}"
        rec["video.frames"] = "ffprobe: frames the file decodes"
        rec["video.bytes"] = "the file's size"
        rec["video.t0_mono_s"] = (f"median over {len(offs)} frames of camera_frame stamp(file frame k + "
                                  f"first_frame) - file pts(k)")
        rec["video.preroll_frames"] = "file frames captured before logging_started (the arm)"
        rec["video.errors"] = "unknown"
        if pts:
            last = len(pts) - 1 + first_frame
            rec["video.note"] = (f"the file's last frame is camera frame {last}"
                                 + (f" at {stamps[last]:.3f} s" if last in stamps else "")
                                 + f"; the log's last camera_frame is {max(stamps)} at {stamps[max(stamps)]:.3f} s"
                                 if stamps else "")

    # --- the verdict and the pad, from events.txt
    verdict = []
    for _, kind, d in ev:
        if kind == "verdict_at_arm":
            m = re.match(r"(PASS|WARN|FAIL) ([^:]+): (.*)$", d)
            if m:
                word, name, detail = m.groups()
                verdict.append([name, {"PASS": None, "WARN": False, "FAIL": True}[word], word == "PASS", detail])
    rec["verdict"] = ("events.txt verdict_at_arm lines as [name, hard, good, detail]; hard is null for a "
                      "PASS (the text does not say)")
    engaged = any(k == "engage" for _, k, _ in ev)
    rec["engaged"] = "events.txt: an `engage` line"
    have_baro = any(k == "verdict_at_arm" and d.startswith("PASS barometer") for _, k, d in ev)
    rec["have_baro"] = "events.txt: the barometer check"
    ov = next(((d.startswith("PASS"), d.split(": ", 1)[1]) for _, k, d in ev
               if k == "verdict_at_arm" and "override mask and switches" in d), None)
    rec["override_config"] = "events.txt: the override-mask check"
    cp = None
    for _, k, d in ev:
        m = re.match(r"(OK|.*?): ([+-][0-9.]+) deg on the file's ([+-][0-9.]+) -> ([+-][0-9.]+) deg, IQR ([0-9.]+) "
                     r"deg over (\d+) frames of gate (\S+) at ([0-9.]+) m", d) if k == "camera_pitch" else None
        if m:
            cp = dict(delta_deg=float(m.group(2)), tilt_deg=float(m.group(4)), file_deg=float(m.group(3)),
                      iqr_deg=float(m.group(5)), n=int(m.group(6)), range_m=float(m.group(8)), gate=m.group(7),
                      ok=m.group(1) == "OK")
    rec["camera_pitch"] = "events.txt: the camera_pitch line (2 decimals)"

    # --- the configuration
    args = cfg_prov = params_prov = params_snap = None
    if config_args:
        r = subprocess.run([sys.executable, os.path.join(REPO, "onboard", "start_sequence.py")]
                           + config_args.split() + ["--print-config"], capture_output=True, text=True)
        if r.returncode == 0:
            cfg = json.loads(r.stdout)            # seqlib.args.config_json: what close_run stores
            args, cfg_prov = cfg["args"], cfg["provenance"]
            params_prov, params_snap = cfg["params_provenance"], cfg["params_snapshot"]
            src = (f"`start_sequence.py {config_args} --print-config` on this tree ({_git_head()}); what "
                   "flew only as far as this tree resolves to it (paths are this checkout's)")
            for k in ("args", "config_provenance", "params_provenance", "params_snapshot"):
                rec[k] = src
        else:
            rec["args"] = f"--print-config failed: {r.stderr.strip().splitlines()[-1:]}"

    # --- the log
    log = stats or {"format": "aigplog", "trailer": False, "records_by_topic": counts,
                    "truncated": None if truncated is None else truncated.get("error")}
    rec["log"] = "the flight.aigplog trailer" if stats else "no trailer: records counted by topic"

    last_event = ev[-1][0] if ev else None
    meta = {
        "clock_note": CLOCK_NOTE,
        "_reconstructed": {
            "written": datetime.date.today().isoformat(),
            "by": "tools/replay/rebuild_meta.py",
            "why": ("the run never closed, so start_sequence never wrote meta.json" + (
                f"; events.txt ends at {last_event:.3f} s" if last_event else "")
                + ("" if stats else "; flight.aigplog has no trailer")),
            "fields": rec,
            "null_means": "the run does not tell",
        },
        "args": args, "config_provenance": cfg_prov, "params_provenance": params_prov,
        "params_snapshot": params_snap,
        "verdict": verdict, "engaged": engaged, "handback": None, "killed": None, "land_reason": None,
        "end_reason": None, "armed_s": None, "boxes": None, "have_baro": have_baro,
        "override_config": ov, "video": video, "camera_pitch": cp, "provenance": None,
        "poller": None, "estimator_predict_max_ms": None, "log": log,
    }
    return meta


def _git_head():
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or "?"
    except OSError:
        return "?"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--first-frame", type=int, required=True,
                    help="the camera frame the video file begins at (video_offset.py measures it)")
    ap.add_argument("--evidence", required=True, help="how --first-frame was established, stored with it")
    ap.add_argument("--config-args", help="start_sequence arguments that resolve to what flew, for `args`")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    meta = build(a.run, a.first_frame, a.evidence, a.config_args)
    text = json.dumps(meta, indent=1, default=str) + "\n"
    if not a.write:
        sys.stdout.write(text)
        return 0
    path = os.path.join(a.run, "meta.json")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        sys.exit(f"{path} exists and is not empty: not replacing it")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
