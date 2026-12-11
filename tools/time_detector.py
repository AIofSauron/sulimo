#!/usr/bin/env python3
"""time_detector.py -- time the detector modes on THIS machine against real recorded footage, with a margin verdict. One command, a few
minutes, changes nothing (no setting, no mode, no power mode, no file outside --out-dir).

    python3 tools/time_detector.py                                       the day-one run file, every mode, every default clip
    python3 tools/time_detector.py --modes ml_gsc --net-onnx models/learned/NEW.onnx      a new main net (its engine built here first)
    python3 tools/time_detector.py --modes ml_gsc --net-engine models/learned/NEW.engine  an engine already built on this machine
    python3 tools/time_detector.py --gsc-engine models/learned/NEW_GSC.int8.engine [--gsc-onnx models/learned/NEW_GSC.onnx]
    python3 tools/time_detector.py --modes v3_gsc --clips 0185_stack,0200_dense

On the Orin, at the flight's power mode (25 W), props off, nothing else running: docs/runbooks/day-one-preflight.md "Time a detector".

WHAT IT DOES. For each mode (--modes; default ml_gsc, v3_gsc, v3, ml, v1pv2_gsc) it makes the mode's launch bundle from the run file (--run, default the
day-one file runs/planned/ml_gsc_course_tilt00_lap60.yaml; tools/ros2/bundle.py --run, as the drone launch makes it), then times it
with mode_probe (the C++ self-check, ros2_ws/src/aigp_nodes/src/mode_probe.cpp) on every clip (--clips; tools/replay/timing_clips.yaml:
real 0122, 0185 and 0200 footage at the camera's own resolution): frames presented at 30 fps, newest wins, the primary detector and GSC
running CONCURRENTLY on every frame as they fly (one process for ml_gsc_combined, as the launch runs it). Each clip is presented whole
(--clip-max-frames = its length) over a window of its own length (at least --min-measure-s), after a --warmup-s warm-up.
A mode the run file does not fly (e.g. v3 on an ml_gsc file) is timed on a copy of the run file with only that mode's own keys
(launch.detector_mode and the options the mode forces: gate_detector, gate_map_preset, gate_map_view_corr) changed, written beside
the results and named in them; every other setting is the run file's.

THE VERDICT. Per mode and clip, mode_probe's own checks (docs/runbooks/mode-probe.md): the primary's p99 processing within 85 % of the
33.3 ms frame (the pass line 28.3 ms), >= 98 % of the presented frames processed, GSC solving >= 95 % of 30 / s with its p99 latency
fresh for the fusion, the detector processes' CPU <= 75 % of the cores. It prints, per mode and clip, the primary's p50 / p99 / max
processing and its end-to-end latency (frame presented -> sightings), the HEADROOM (28.3 ms - p99, and 33.3 ms - p99), dropped frames
(presented, not processed: newest wins), late frames (a result more than 33.3 ms after its frame), every stage's p50 / p99 (main net:
letterbox, TensorRT, decode, pose; V3: its total; GSC: net, chain, latency, solved / s), the CPU, and the verdict. A mode PASSES when
every clip passes; its margin is its smallest headroom. Exit 0: every mode timed passes; 1: one does not (or could not be timed);
3: REFUSED (a Jetson not at the flight power mode); 2: usage.

THE POWER MODE is read (nvpmodel -q, the GPU's devfreq clock), never changed. On a Jetson anything but 25 W (Neel 2026-11-22/23: the
flight stays at 25 W, as flown at PQ1) is REFUSED before any timing: numbers at another power mode are not the flight's. On a machine
that is not a Jetson (the laptop) it says so, times anyway, and labels every line LAPTOP: those are never the Orin's numbers.

A NEW MODEL. --net-onnx X.onnx: the main net's engine X.engine (+ .json sidecar) is used when it was built on this machine from exactly
that ONNX (the sidecar's onnx_sha256), else built here first with onboard/net_engine.py (the command is printed; minutes on the Orin;
--no-build refuses instead). --net-engine E: an engine built here, used as is (its sidecar's decoder selects the decode, as the node
does). --gsc-engine E [--gsc-onnx O]: GSC's, built from O with net_engine.py when missing. Nothing is installed or renamed: the run file
and the manifest still name the recommended models; this only times.

OUTPUT: OUT/timing.json (every row, every verdict's numbers, the power mode, the machine, the code revision, the run file's sha256, the
clips' and engines' sha256) and OUT/timing.txt (the tables), OUT = --out-dir (default ~/time_detector/<stamp>). Keep them with the
flight's records. Offline tooling (Python) around the C++ probe; it reads no environment variable and sets none.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))
sys.path.insert(0, os.path.join(REPO, "onboard"))

import preflight_day_one as pf  # noqa: E402

DEFAULT_RUN = "runs/planned/ml_gsc_course_tilt00_lap60.yaml"     # day one's first autonomous run (Neel 2026-12-05)
CLIPS_FILE = "tools/replay/timing_clips.yaml"
ALL_MODES = ("ml_gsc", "v3_gsc", "v3", "ml", "v1pv2_gsc")      # ml and v1pv2_gsc since 2026-12-06 (Neel)
NO_GSC_MODES = pf.NO_GSC_MODES                                  # v3, ml: no GSC (its columns n/a)
MAIN_NET_MODES = ("ml_gsc", "ml")                                # the modes that run the main net
FLIGHT_POWER_MODE = pf.FLIGHT_POWER_MODE                         # "25W"
MARGIN = 0.85                                                    # mode_probe's --margin default: the pass line is 85 % of the frame
BUDGET_MS = 1000.0 / pf.TIMING_HZ                               # 33.3 ms at 30 fps (Neel 2026-11-11: >= 30 fps)
PASS_LINE_MS = MARGIN * BUDGET_MS                                # 28.3 ms
EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_REFUSED = 0, 1, 2, 3
# the stages printed per mode: (label, verdict path under measurements)
MAIN_STAGES = (("letterbox", "main.letterbox_ms"), ("tensorrt", "main.tensorrt_ms"), ("decode", "main.decode_ms"), ("pose", "main.pose_stage_ms"))
V3_STAGES = (("v3 total", "main.pose_stage_ms"),)
GSC_STAGES = (("gsc net", "gsc.net_wall_ms"), ("gsc chain", "gsc.chain_wall_ms"), ("gsc latency", "gsc.latency_ms"))


# ------------------------------------------------------------------------------------------------ pure parts (tested) ----
def power_verdict(state):
    """(status, text) of the power state: PASS (a Jetson at 25 W), REFUSED (a Jetson at another or an unreadable mode) or LAPTOP (not a
    Jetson: timed, labelled, never the Orin's numbers). Pure."""
    clock = ""
    if state.get("gpu_clock_hz"):
        clock = ", GPU clock %.0f MHz (max %s)" % (state["gpu_clock_hz"] / 1e6,
                                                   "%.0f MHz" % (state["gpu_clock_max_hz"] / 1e6) if state.get("gpu_clock_max_hz") else "?")
    if not state.get("jetson"):
        return "LAPTOP", ("not a Jetson (no /etc/nv_tegra_release): no power mode to check; these are THIS machine's numbers"
                          + (f" ({state['device']})" if state.get("device") else "") + ", never the Orin's" + clock)
    mode = state.get("power_mode")
    if not mode:
        return "REFUSED", f"a Jetson whose power mode could not be read (nvpmodel -q: {state.get('nvpmodel') or 'no answer'}): refusing to time" + clock
    if not re.search(r"(^|\D)25\s*W", mode):
        return "REFUSED", (f"power mode {mode}, not the flight's {FLIGHT_POWER_MODE}: refusing to time (numbers at another power mode are not "
                           f"the flight's). Nothing was changed; the team sets the power mode, this tool only reads it" + clock)
    return "PASS", f"power mode {mode} (the flight's {FLIGHT_POWER_MODE})" + clock


def _get(d, path):
    for k in path.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def _r(x, nd=1):
    return round(float(x), nd) if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x else None


def _stat(meas, path):
    s = _get(meas, path) or {}
    return dict(p50=_r(s.get("p50")), p99=_r(s.get("p99")), max=_r(s.get("max")))


def timing_row(mode, clip, verdict, why=None):
    """one (mode, clip) row from a mode_probe verdict (None: none was written, `why` says why). Pure: rounded numbers, fixed keys."""
    row = dict(mode=mode, clip=clip, ok=None, verdict="could not run: " + (why or "no verdict"), reasons=[why or "no verdict"],
               presented=None, processed=None, dropped=None, kept_frac=None, late=None, over_budget=None, processing_ms=None,
               latency_ms=None, headroom_ms=None, budget_headroom_ms=None, stages={}, gsc=None, cpu_cores=None, clip_frames=None,
               tap=None, device=None, power_mode=None)
    if not isinstance(verdict, dict) or "pass" not in verdict:
        return row
    meas = verdict.get("measurements") or {}
    th = verdict.get("thresholds") or {}
    budget = float(th.get("budget_ms") or BUDGET_MS)
    line = float(th.get("margin") or MARGIN) * budget
    m = meas.get("main") or {}
    proc, lat = _stat(meas, "main.processing_ms"), _stat(meas, "main.latency_ms")
    reasons = [str(r) for r in verdict.get("reasons") or []]
    ok = bool(verdict.get("pass"))
    pres, done = m.get("presented"), m.get("processed")
    stages = {k: _stat(meas, p) for k, p in (MAIN_STAGES if mode in MAIN_NET_MODES else V3_STAGES)}
    gsc = None
    if mode not in NO_GSC_MODES and isinstance(meas.get("gsc"), dict):
        g = meas["gsc"]
        gsc = dict(solved_hz=_r(g.get("solved_hz")), late=g.get("late_frames"), **{k: _stat(meas, p) for k, p in GSC_STAGES})
    p99 = proc["p99"]
    row.update(ok=ok, reasons=reasons, verdict="PASS" if ok else "FAIL: " + (reasons[0] if reasons else "a check failed"),
               presented=pres, processed=done, dropped=(int(pres - done) if isinstance(pres, (int, float)) and isinstance(done, (int, float)) else None),
               kept_frac=_r(m.get("processed_frac"), 4), late=m.get("late_frames"), over_budget=m.get("over_budget_processing"),
               processing_ms=proc, latency_ms=lat, headroom_ms=_r(line - p99, 1) if p99 is not None else None,
               budget_headroom_ms=_r(budget - p99, 1) if p99 is not None else None, stages=stages, gsc=gsc,
               cpu_cores=_r(_get(meas, "cpu.children_cores"), 2), clip_frames=meas.get("clip_frames"), tap=meas.get("tap"),
               device=(verdict.get("inputs") or {}).get("device") or None, power_mode=(verdict.get("inputs") or {}).get("power_mode") or None)
    if any(r.startswith("error: ") for r in reasons):
        row.update(ok=None, verdict="could not run: " + reasons[0][len("error: "):])
    return row


def mode_verdicts(rows, modes):
    """{mode: dict(ok, verdict, margin_ms, worst_clip)}: a mode passes when every clip passed; its margin is the smallest headroom"""
    out = {}
    for mode in modes:
        rs = [r for r in rows if r["mode"] == mode]
        heads = [(r["headroom_ms"], r["clip"]) for r in rs if r["headroom_ms"] is not None]
        worst = min(heads) if heads else (None, None)
        bad = [r for r in rs if r["ok"] is not True]
        ok = bool(rs) and not bad
        if ok:
            text = f"PASS on all {len(rs)} clips: margin {worst[0]:+.1f} ms to the {PASS_LINE_MS:.1f} ms pass line (worst clip {worst[1]})"
        elif not rs:
            text = "FAIL: not timed"
        else:
            text = f"FAIL on {len(bad)} of {len(rs)} clips (first: {bad[0]['clip']}: {bad[0]['verdict']})" + \
                   (f"; smallest headroom {worst[0]:+.1f} ms ({worst[1]})" if worst[0] is not None else "")
        out[mode] = dict(ok=ok, verdict=text, margin_ms=worst[0], worst_clip=worst[1])
    return out


def overall(power_status, verdicts):
    """(exit code, the last line)"""
    if power_status == "REFUSED":
        return EXIT_REFUSED, "REFUSED: not at the flight power mode; nothing was timed"
    bad = [m for m, v in verdicts.items() if not v["ok"]]
    where = "LAPTOP (not the Orin): " if power_status == "LAPTOP" else "Orin at 25 W: "
    if bad:
        return EXIT_FAIL, where + "NOT every mode keeps up: " + ", ".join(f"{m} ({verdicts[m]['verdict']})" for m in bad)
    return EXIT_OK, where + "every mode timed keeps up: " + ", ".join(f"{m} margin {v['margin_ms']:+.1f} ms" for m, v in verdicts.items())


def _c(v, fmt="%g"):
    return "-" if v is None else fmt % v


def _trio(s, keys=("p50", "p99", "max")):
    return "-" if not s else " / ".join(_c(s.get(k)) for k in keys)


def table_text(rows, label):
    """the printed tables: the margin table (one row per mode and clip) and the stage table. Pure."""
    head = ("mode", "clip", "primary proc p50/p99/max ms", "e2e p50/p99 ms", f"headroom to {PASS_LINE_MS:.1f} / {BUDGET_MS:.1f}",
            "dropped", "late", "GSC p50/p99 ms", "GSC late", "GSC /s", "CPU", "verdict")
    cells = [list(head)]
    for r in rows:
        g = r["gsc"]
        cells.append([r["mode"], r["clip"], _trio(r["processing_ms"]), _trio(r["latency_ms"], ("p50", "p99")),
                      "-" if r["headroom_ms"] is None else f"{r['headroom_ms']:+.1f} / {r['budget_headroom_ms']:+.1f}",
                      "-" if r["dropped"] is None else f"{r['dropped']}/{r['presented']}", _c(r["late"]),
                      "n/a" if r["mode"] in NO_GSC_MODES else _trio((g or {}).get("gsc latency"), ("p50", "p99")),
                      "n/a" if r["mode"] in NO_GSC_MODES else _c((g or {}).get("late")),
                      "n/a" if r["mode"] in NO_GSC_MODES else _c((g or {}).get("solved_hz")), _c(r["cpu_cores"]), r["verdict"][:90]])
    st = [["mode", "clip", "stage p50 / p99 ms ..."]]
    for r in rows:
        parts = [f"{k} {_trio(v, ('p50', 'p99'))}" for k, v in (r["stages"] or {}).items()]
        if r["gsc"]:
            parts += [f"{k} {_trio(r['gsc'][k], ('p50', 'p99'))}" for k, _ in GSC_STAGES if k != "gsc latency"]
        st.append([r["mode"], r["clip"], "; ".join(parts) or "-"])

    def fmt(cs):
        w = [max(len(c[i]) for c in cs) for i in range(len(cs[0]))]
        lines = ["  ".join(c[i].ljust(w[i]) for i in range(len(c))).rstrip() for c in cs]
        lines.insert(1, "  ".join("-" * x for x in w))
        return "\n".join(lines)
    return (f"[{label}] at {pf.TIMING_HZ:g} fps, the primary and GSC concurrently; pass line {PASS_LINE_MS:.1f} ms "
            f"({int(MARGIN * 100)} % of {BUDGET_MS:.1f} ms) on the primary's p99 processing\n" + fmt(cells) + "\n\nstages:\n" + fmt(st))


def mode_run_yaml(run, mode):
    """the run file's mapping for timing `mode`: None when it is the run file's own mode (the file is used as is); else a copy with only
    launch.detector_mode and the keys the mode forces (seqlib.run_file.DETECTOR_MODES) set to the mode's"""
    from seqlib import run_file as rfm
    own = ((run.get("launch") or {}).get("detector_mode")) or pf.DEFAULT_DETECTOR_MODE
    if own == mode:
        return None
    out = json.loads(json.dumps(run))
    out.setdefault("launch", {})["detector_mode"] = mode
    for name, want in rfm.DETECTOR_MODES[mode]["opts"]:
        if name == "--run-config":
            continue
        key, val = rfm._opt_key(name, want)
        if key in out:
            out[key] = val
    return out


def resolve_clips(spec, registry, repo=REPO):
    """[(name, mkv path)] of --clips: None / 'default' -> the registry's default clips; 'all' -> every one; else comma-separated names or
    .mkv paths (each with its .pose.csv beside it). Raises ValueError on an unknown name."""
    clips = registry.get("clips") or {}
    if spec in (None, "", "default"):
        names = [n for n, c in clips.items() if c.get("default")]
    elif spec == "all":
        names = list(clips)
    else:
        names = [s.strip() for s in spec.split(",") if s.strip()]
    out = []
    for n in names:
        if n in clips:
            out.append((n, os.path.join(repo, clips[n]["file"])))
        elif n.endswith(".mkv"):
            out.append((os.path.splitext(os.path.basename(n))[0], os.path.abspath(os.path.expanduser(n))))
        else:
            raise ValueError(f"--clips {n}: not in {CLIPS_FILE} ({', '.join(clips)}) and not a .mkv")
    if not out:
        raise ValueError("--clips: no clip")
    return out


def clip_frames(mkv):
    """the clip's frame count from its pose file (one row per frame), or None"""
    try:
        with open(mkv + ".pose.csv", encoding="utf-8") as f:
            return sum(1 for ln in f if ln[:1].isdigit())
    except OSError:
        return None


def measure_s(frames, floor):
    """the measuring window: the clip's own length at 30 fps (every frame presented once), at least `floor` s"""
    return max(float(floor), round((frames or 0) / pf.TIMING_HZ, 1))


def probe_argv(base, frames, meas_s, warmup_s, net_engine=None, gsc_onnx=None, gsc_engine=None):
    """mode_probe's argv: preflight's (the bundle's node params, 30 fps, --force 1, the form) with this tool's clip length, window and
    model overrides appended (mode_probe takes the last value of a repeated option)"""
    cmd = list(base) + ["--clip-max-frames", str(int(frames)), "--measure-s", "%g" % meas_s, "--warmup-s", "%g" % warmup_s]
    if net_engine:
        cmd += ["--net-engine", net_engine]
    if gsc_engine:
        cmd += ["--gsc-engine", gsc_engine] + (["--gsc-onnx", gsc_onnx] if gsc_onnx else ["--gsc-onnx", gsc_engine])
    return cmd


def build_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--run", default=None, metavar="RUN_FILE", help=f"the run file whose settings are timed (default {DEFAULT_RUN})")
    ap.add_argument("--drone", default=None, help="time the run file as this drone (its calibration and FC dump); default the run file's own "
                    "`drone:`, refused when neither this nor --run is given and the board is another drone (~/.drone_name)")
    ap.add_argument("--modes", default=",".join(ALL_MODES), help="comma-separated: ml_gsc, v3_gsc, v3, ml, v1pv2_gsc (default all five)")
    ap.add_argument("--clips", default=None, help=f"names from {CLIPS_FILE} (default its default clips; 'all'), or CLIP.mkv paths "
                    "with CLIP.mkv.pose.csv beside them")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--net-onnx", default=None, help="a main net ONNX: its engine (same name, .engine) is built here first when missing or "
                   "built from another ONNX")
    g.add_argument("--net-engine", default=None, help="a main net engine built on this machine (with its .json sidecar), used as is")
    ap.add_argument("--net-decode", default=None, help="--net-onnx's decode for the build (default: the ONNX sidecar's `decoder`, else "
                    "net_engine.py's default)")
    ap.add_argument("--gsc-engine", default=None, help="a GSC engine to time instead of the run file's")
    ap.add_argument("--gsc-onnx", default=None, help="the ONNX --gsc-engine is built from when it is missing (net_engine.py, --decode none)")
    ap.add_argument("--no-build", action="store_true", help="never build an engine: refuse (with the command) when one is missing")
    ap.add_argument("--warmup-s", type=float, default=3.0)
    ap.add_argument("--min-measure-s", type=float, default=10.0, help="the window is the clip's length, at least this (default 10 s)")
    ap.add_argument("--out-dir", default=None, help="default ~/time_detector/<stamp>")
    ap.add_argument("--label", default=None, help="printed on the table (default: the machine and its power mode)")
    ap.add_argument("--trt-root", default=None, help="a pip-layout TensorRT (a laptop's /opt/trt103) for an engine build; a Jetson needs none")
    ap.add_argument("--probe-green-sms", type=int, default=0, metavar="N", help="a LAPTOP imitating the Orin NX's 8 SMs only; 0 on the Orin")
    ap.add_argument("--ros-setup", default="/opt/ros/humble/setup.bash")
    ap.add_argument("--ws-setup", default=None, help="the built workspace's install/setup.bash (default ros2_ws/install/setup.bash here)")
    a = ap.parse_args(argv)
    a.run_typed, a.run = a.run is not None, a.run or DEFAULT_RUN
    a.modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    for m in a.modes:
        if m not in ALL_MODES:
            ap.error(f"--modes {m}: one of {', '.join(ALL_MODES)}")
    if not a.modes:
        ap.error("--modes: none")
    if len(set(a.modes)) != len(a.modes):
        ap.error("--modes: a mode twice")
    if (a.net_onnx or a.net_engine) and not any(m in MAIN_NET_MODES for m in a.modes):
        ap.error("--net-onnx / --net-engine is the main net: only ml_gsc and ml run it (add one to --modes)")
    if a.gsc_onnx and not a.gsc_engine:
        ap.error("--gsc-onnx needs --gsc-engine (the engine to time; built from the ONNX when missing)")
    if a.gsc_engine and all(m in NO_GSC_MODES for m in a.modes):
        ap.error(f"--gsc-engine: {', '.join(a.modes)} run no GSC")
    if a.net_decode and not a.net_onnx:
        ap.error("--net-decode is for --net-onnx's build")
    if a.warmup_s < 0 or a.min_measure_s <= 0:
        ap.error("--warmup-s >= 0 and --min-measure-s > 0")
    return a


# ------------------------------------------------------------------------------------------------ the machine ----
def run_cmd(cmd, timeout=30):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=REPO)    # the repo-relative paths it passes
        return p.returncode, (p.stdout + p.stderr).strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        return None, str(e)


def power_state():
    """what the machine says, read only: Jetson or not, nvpmodel's mode, the GPU's devfreq clock, the CUDA device"""
    st = dict(jetson=pf.on_jetson(), power_mode=None, nvpmodel=None, gpu_clock_hz=None, gpu_clock_max_hz=None, device=None)
    rc, nv = run_cmd(["nvpmodel", "-q"], 10)
    if rc == 0:
        st["nvpmodel"] = nv
        m = re.search(r"NV Power Mode:\s*(\S+)", nv)
        st["power_mode"] = m.group(1) if m else None
    for cur in sorted(glob.glob("/sys/devices/platform/*gpu*/devfreq/*/cur_freq")):
        try:
            st["gpu_clock_hz"] = int(open(cur).read().strip())
            st["gpu_clock_max_hz"] = int(open(cur.replace("cur_freq", "max_freq")).read().strip())
        except (OSError, ValueError):
            pass
        break
    rc, out = run_cmd(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], 15)
    if rc == 0 and out:
        st["device"] = out.splitlines()[0].strip()
    return st


def other_jobs():
    """processes that would slow the timing (another probe, a launch, a build, a simulator), read from ps"""
    rc, out = run_cmd(["ps", "-eo", "pid,args"], 10)
    if rc != 0:
        return []
    pat = re.compile(r"mode_probe|ros2 launch|aigp_nodes/lib|colcon|native/build\.sh|gz sim|ruby .*gz|net_engine\.py build|trtexec")
    me = str(os.getpid())
    return [ln.strip()[:160] for ln in out.splitlines()[1:] if pat.search(ln) and ln.split()[0] != me and "time_detector" not in ln]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sidecar(engine):
    try:
        return json.load(open(engine + ".json", encoding="utf-8"))
    except (OSError, ValueError):
        return None


def engine_build_cmd(a, onnx, engine=None, precision=None, decode=None):
    cmd = [sys.executable, "-s", os.path.join(REPO, "onboard", "net_engine.py")] + (["--trt-root", a.trt_root] if a.trt_root else []) + ["build", onnx]
    if engine:
        cmd += ["--out", engine]
    if precision:
        cmd += ["--precision", precision]
    if decode:
        cmd += ["--decode", decode]
    if not pf.on_jetson():
        cmd += ["--builder", "python"]                 # a laptop has TensorRT's Python wheel, no trtexec (net_engine.py's docstring)
    return cmd


def ensure_engine(a, onnx, engine, decode, precision, what, log_dir):
    """engine path ready to time, building it from `onnx` when missing or built from another ONNX. Raises SystemExit with the command
    when --no-build (or the build failed)."""
    onnx_sha = sha256(onnx) if onnx and os.path.isfile(onnx) else None
    sc = sidecar(engine)
    if os.path.isfile(engine) and sc and (onnx_sha is None or sc.get("onnx_sha256") in (None, onnx_sha)):
        return engine, False
    if not onnx or not os.path.isfile(onnx):
        raise SystemExit(f"time_detector: {what}: no engine {engine} (with its .json) and no ONNX to build it from")
    cmd = engine_build_cmd(a, onnx, engine if what == "GSC" else None, precision, decode)
    why = "missing" if not os.path.isfile(engine) or not sc else f"built from another ONNX (sidecar onnx_sha256 {str(sc.get('onnx_sha256'))[:12]})"
    if a.no_build:
        raise SystemExit(f"time_detector: {what} engine {engine} is {why}; build it on this machine:\n  " + " ".join(cmd))
    print(f"time_detector: {what} engine {engine} is {why}: building it here (minutes):\n  " + " ".join(cmd), flush=True)
    log = os.path.join(log_dir, f"engine_build_{what.replace(' ', '_')}.log")
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    sc = sidecar(engine)
    if not os.path.isfile(engine) or not sc or (onnx_sha and sc.get("onnx_sha256") not in (None, onnx_sha)):
        raise SystemExit(f"time_detector: the {what} engine build failed (exit {rc}; {log})")
    if rc != 0:      # net_engine.py's own `check` can fail for reasons that are not the engine's (the audit's _gate_net_native note)
        print(f"time_detector: net_engine.py exit {rc}, but the engine and its sidecar were written ({log})", flush=True)
    return engine, True


def engine_record(engine):
    if not engine or not os.path.isfile(engine):
        return None
    sc = sidecar(engine) or {}
    return dict(path=engine, sha256=sha256(engine), onnx=sc.get("onnx"), onnx_sha256=sc.get("onnx_sha256"), trt_version=sc.get("trt_version"),
                device=sc.get("device"), decoder=sc.get("decoder"), precision=sc.get("precision"))


def wrong_drone(a, run, board):
    """why the default run file is not this board's, or None: nothing typed and another drone's file would time another drone's settings"""
    if a.run_typed or a.drone or not board or board == run.get("drone"):
        return None
    return (f"this board is {board} (~/.drone_name) and {a.run} is {run.get('drone')}'s: --drone {board} times it as {board}, "
            f"--run FILE times another run file")


def in_repo(p):
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def main(argv=None):
    a = build_args(argv)
    import yaml
    run_path = a.run if os.path.isabs(a.run) else (a.run if os.path.isfile(a.run) else os.path.join(REPO, a.run))
    if not os.path.isfile(run_path):
        print(f"time_detector: no run file {a.run}", file=sys.stderr)
        return EXIT_USAGE
    run_path = os.path.abspath(run_path)
    run = yaml.safe_load(open(run_path, encoding="utf-8")) or {}
    sys.path.insert(0, os.path.join(REPO, "flight_client"))
    import drone_identity
    why = wrong_drone(a, run, drone_identity.file_name())
    if why:
        print(f"time_detector: {why}", file=sys.stderr)
        return EXIT_USAGE
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = os.path.abspath(os.path.expanduser(a.out_dir or os.path.join("~", "time_detector", stamp)))
    os.makedirs(out, exist_ok=True)
    power = power_state()
    pstat, ptext = power_verdict(power)
    label = a.label or (("Orin " + (power.get("power_mode") or "?")) if power["jetson"] else "LAPTOP " + (power.get("device") or "(no GPU named)"))
    rec = dict(tool="tools/time_detector.py", started=stamp, clock_note="no RTC on the board: the stamp may restart at every boot",
               label=label, host=os.uname().nodename if hasattr(os, "uname") else None, power=dict(status=pstat, text=ptext, **power),
               run_file=dict(path=run_path, sha256=sha256(run_path), detector_mode=(run.get("launch") or {}).get("detector_mode")),
               drone=a.drone or run.get("drone"),
               modes=a.modes, budget_ms=round(BUDGET_MS, 2), pass_line_ms=round(PASS_LINE_MS, 2), camera_hz=pf.TIMING_HZ,
               advisory="this changes nothing: the mode and models that fly are the run file's", argv=sys.argv[1:] if argv is None else list(argv))
    try:
        from seqlib import launch_record as lr
        code = lr.code_record(REPO)
        code.pop("modules", None)
        rec["code"] = code
    except Exception as e:   # noqa: BLE001 -- the record is best effort; the timing does not depend on it
        rec["code"] = f"unreadable: {e.__class__.__name__}: {e}"
    print(f"time_detector: {label}; {ptext}", flush=True)
    jobs = other_jobs()
    rec["other_jobs"] = jobs
    if jobs:
        print("time_detector: WARNING other jobs are running (they slow every row; stop them and run again before deciding):\n  " +
              "\n  ".join(jobs[:8]), flush=True)

    def finish(rows, verdicts, code, last):
        rec.update(rows=rows, mode_verdicts=verdicts, exit_code=code, verdict=last,
                   text=(table_text(rows, label) if rows else "") + "\n\n" + "\n".join(f"{m}: {v['verdict']}" for m, v in verdicts.items()) +
                   f"\n\n{last}\n")
        json.dump(rec, open(os.path.join(out, "timing.json"), "w", encoding="utf-8", newline="\n"), indent=1, sort_keys=True)
        open(os.path.join(out, "timing.txt"), "w", encoding="utf-8", newline="\n").write(f"{label}; {ptext}\nrun file {run_path}\n\n" + rec["text"])
        print("\n" + rec["text"] + f"time_detector: {os.path.join(out, 'timing.json')} and timing.txt", flush=True)
        return code

    if pstat == "REFUSED":
        return finish([], {}, *overall(pstat, {}))
    # what the timing needs here
    a.ws_setup = a.ws_setup or os.path.join(REPO, "ros2_ws", "install", "setup.bash")
    pa = argparse.Namespace(ros_setup=a.ros_setup, ws_setup=a.ws_setup, probe_green_sms=a.probe_green_sms, laptop=True)
    missing = []
    if not os.path.isfile(a.ros_setup) or not os.path.isfile(a.ws_setup):
        missing.append(f"ROS 2 ({a.ros_setup}) and the built workspace ({a.ws_setup}): ros2_ws/build.sh (docs/runbooks/deploy-and-fly.md 1b)")
    elif not os.access(pf.probe_exe(pa) or "", os.X_OK):
        missing.append(f"mode_probe at {pf.probe_exe(pa)} (ros2_ws/build.sh with TensorRT)")
    registry = yaml.safe_load(open(os.path.join(REPO, CLIPS_FILE), encoding="utf-8")) or {}
    try:
        clips = resolve_clips(a.clips, registry)
    except ValueError as e:
        print(f"time_detector: {e}", file=sys.stderr)
        return EXIT_USAGE
    for name, mkv in clips:
        if not os.path.isfile(mkv) or not os.path.isfile(mkv + ".pose.csv"):
            missing.append(f"clip {name}: {mkv} (+ .pose.csv): tools/fetch_models.sh, then sync-drone.sh push (models/)")
    if missing:
        print("time_detector: cannot time here:\n  " + "\n  ".join(missing), file=sys.stderr)
        return finish([], {m: dict(ok=False, verdict="FAIL: not timed: " + missing[0], margin_ms=None, worst_clip=None) for m in a.modes},
                      EXIT_FAIL, "NOT TIMED: " + "; ".join(missing))
    rec["clips"] = [dict(name=n, path=p, frames=clip_frames(p), sha256=sha256(p), pose_sha256=sha256(p + ".pose.csv"),
                         timing_only=("TIMING ONLY" in open(p + ".pose.csv", encoding="utf-8").read(400))) for n, p in clips]
    # the models: the run file's, or the one given (built here when asked and missing)
    net_engine = gsc_engine = gsc_onnx = None
    if a.net_onnx:
        onnx = in_repo(a.net_onnx)
        dec = a.net_decode or ((json.load(open(onnx + ".json", encoding="utf-8")).get("decoder")) if os.path.isfile(onnx + ".json") else None)
        net_engine, built = ensure_engine(a, onnx, os.path.splitext(onnx)[0] + ".engine", dec, None, "main net", out)
        rec["net_built_here"] = built
    elif a.net_engine:
        net_engine = in_repo(a.net_engine)
        if not os.path.isfile(net_engine) or not sidecar(net_engine):
            print(f"time_detector: --net-engine {net_engine}: not there with its .json sidecar (onboard/net_engine.py build ONNX)", file=sys.stderr)
            return EXIT_USAGE
    if a.gsc_engine:
        gsc_engine = in_repo(a.gsc_engine)
        gsc_onnx = in_repo(a.gsc_onnx) if a.gsc_onnx else None
        prec = "int8" if "int8" in os.path.basename(gsc_engine) else "fp16"
        gsc_engine, built = ensure_engine(a, gsc_onnx, gsc_engine, "none", prec, "GSC", out)
        rec["gsc_built_here"] = built
    rec["net_engine"], rec["gsc_engine"] = engine_record(net_engine), engine_record(gsc_engine)

    rows = []
    for mode in a.modes:
        d = os.path.join(out, mode)
        os.makedirs(d, exist_ok=True)
        derived = mode_run_yaml(run, mode)
        rf = run_path
        if derived is not None:
            rf = os.path.join(d, "run_for_timing.yaml")
            with open(rf, "w", encoding="utf-8", newline="\n") as f:
                f.write(f"# tools/time_detector.py: {run_path} with only detector_mode {mode} and the keys that mode forces changed; "
                        "for TIMING only, never flown\n" + yaml.safe_dump(derived, sort_keys=False))
        bpath = os.path.join(d, "bundle.json")
        rc, txt = run_cmd([sys.executable, "-s", os.path.join(REPO, "tools", "ros2", "bundle.py"), "--run", rf, "--launch", "drone", "--set",
                           f"detector_mode={mode}"] + (["--set", f"drone={a.drone}"] if a.drone else []) + ["--out", bpath], 240)
        if rc != 0 or not os.path.isfile(bpath):
            for name, _ in clips:
                rows.append(timing_row(mode, name, None, f"the {mode} bundle could not be made: {(txt or '')[-300:]}"))
            continue
        bundle = json.load(open(bpath, encoding="utf-8"))
        for name, mkv in clips:
            cd = os.path.join(d, name)
            shutil.rmtree(cd, ignore_errors=True)
            os.makedirs(cd)
            n = clip_frames(mkv)
            ms = measure_s(n, a.min_measure_s)
            vpath = os.path.join(cd, "verdict.json")
            base = pf.mode_probe_cmd(pa, mode, bpath, bundle, vpath, cd, clip=mkv)
            cmd = probe_argv(base, n, ms, a.warmup_s, net_engine if mode in MAIN_NET_MODES else None,
                             gsc_onnx if mode not in NO_GSC_MODES else None, gsc_engine if mode not in NO_GSC_MODES else None)
            print(f"time_detector: {mode} on {name} ({n} frames, {ms:g} s measured after {a.warmup_s:g} s)", flush=True)
            body = " ".join(f"'{c}'" for c in cmd)
            rc, txt = run_cmd(pf.ros_command(pa, f"cd '{REPO}' && {body} > '{os.path.join(cd, 'probe.out')}' 2> '{os.path.join(cd, 'probe.err')}'"),
                              pf.PROBE_TIMEOUT_S + 60)
            v = None
            try:
                v = json.load(open(vpath, encoding="utf-8"))
            except (OSError, ValueError):
                pass
            err = ""
            if os.path.isfile(os.path.join(cd, "probe.err")):
                err = open(os.path.join(cd, "probe.err"), encoding="utf-8", errors="replace").read()[-300:].strip()
            row = timing_row(mode, name, v, None if v else f"mode_probe exit {rc}: {err or txt}")
            row["verdict_file"] = os.path.relpath(vpath, out)
            row["run_file_timed"] = os.path.relpath(rf, out) if derived is not None else run_path
            rows.append(row)
            print(f"time_detector: {mode} on {name}: {row['verdict']}" + ("" if row["headroom_ms"] is None else
                  f"; p99 {row['processing_ms']['p99']} ms, headroom {row['headroom_ms']:+.1f} ms"), flush=True)
    verdicts = mode_verdicts(rows, a.modes)
    return finish(rows, verdicts, *overall(pstat, verdicts))


if __name__ == "__main__":
    sys.exit(main())
