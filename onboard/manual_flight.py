#!/usr/bin/env python3
"""Record a piloted (manual) flight: ONE command, nothing to set, everything recorded.

    python3 ~/target/manual_flight.py               # on the board, the drone on the pad, the pilot holding the radio

It checks the drone (PASS / FAIL, with what to do), prints ``RECORDING READY -- arm when ready; Ctrl-C to stop`` and then
writes one run folder per flight, from the arm to the disarm, with the 10 s before the arm in front (the still seconds on
the pad). It keeps going until Ctrl-C, so one start covers all of the pilot's packs; after each disarm it prints that
flight's summary. It is sysid_logger.py underneath (the flown PQ1 logger), so it is READ-ONLY to the FC: MSP requests
only, never MSP_SET_RAW_RC, never an arm or a setting. The pilot flies from the radio as without it.

What each flight's folder (~/flightlogs/<NNNN>_manual/) holds:
    flight.aigplog   every MSP stream the airframe has (sysid_logger.yaml: imu, attitude, rc = the sticks, motor,
                     status, esc = bidirectional-DShot RPM, battery, altitude; no GPS on Gollum), the camera's frames and
                     the events, on CLOCK_MONOTONIC
    camera.mkv       the camera at the FLIGHT's settings (the run file -> sysid_logger.flight_camera,
                     the function the ROS 2 graph's bundle takes vision.camera from), so the velocity replay
                     (tools/sysid/piloted_velocity.py) sees the frames a flight would
    meta.yaml        the FC's identity and its configuration as MSP reads it, the settings used, and `recording`:
                     this command's settings and their sources, the RUN FILE (path, sha256, content, its layers, the
                     resolved launch arguments), the drone's name, the camera tilt, the checks, the board (power mode,
                     clocks, temperatures, L4T), the code revision
    resolved_run.json   the run file resolved the way a flight launch's is (seqlib.run_file.resolved_run); its sha256 is in meta.yaml
    summary.md, blackbox_pairing.md   as sysid_logger writes them
    code/            the exact source of every recorder file that ran, with their sha256 (code/SHA256SUMS)
    fc_dump_saved/   the committed Betaflight dump the run file names (onboard/fc_config/<drone>/<dump>/): the saved
                     record of the FC's settings, NOT read from the FC now (the CLI would stop MSP and reboot the FC)
    camera_intrinsics.json   the drone's calibration, as the flight graph reads it

THE RUN FILE. Like every run, a manual flight is described by ONE committed run file: runs/planned/manual.yaml, the default.
It is ml_gsc_course.yaml (the same drone, camera, FC dump, launch arguments and node parameters) but for three things: the camera
mounted 0 deg up, the day-one mount (camera_tilt_planned_deg 0, DET_CAMERA_TILT_DEG 0), its tilt-0 heading table
(traj_loop21_yaw_tilt00.csv, never flown here), and the map fusion's view correlation OFF (gate_map_view_corr false, the count rule). For another tilt or setup: `--run runs/planned/manual_tilt15.yaml`, a file the team
commits (copy manual.yaml, change the tilt, its table and DET_CAMERA_TILT_DEG). There is no tilt flag: the run file is the one
source, so what was flown is exactly what is committed, and meta.yaml says which file (path, sha256, content).

Optional flags (none is needed): --run RUN_FILE (another committed run file), --name NAME (folder suffix), --check (the checks
only, then exit), --out DIR, --port DEV. For the tests:
--camera-test (a test pattern at the flight's size), --duration S, --config FILE.

After the flight: ./sync-drone.sh gollum pull, then tools/sysid/piloted_velocity.py RUN
(docs/runbooks/piloted-plant-flight.md). No environment variable is read.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)               # the checkout, or the board's ~ (where ~/target, ~/runs, ~/flight_client live)
sys.path.insert(0, os.path.join(HERE, "msp"))
sys.path.insert(0, HERE)

import sysid_logger as slog  # noqa: E402

yaml = slog.yaml
msp = slog.msp
DEFAULT_CONFIG = os.path.join(HERE, "manual_flight.yaml")
READY = "RECORDING READY -- arm when ready; Ctrl-C to stop"
EST_RECORD_BYTES_S = 50e3                  # the FC records and frame stamps, generously (~10 kB/s measured)

FIX = {                                    # what to do when a stream does not answer
    "esc": "bidirectional DShot telemetry off? (dshot_bidir ON in Betaflight; the team's change, in Configurator)",
    "altitude": "no barometer detected? (Betaflight's Setup tab sensors)",
}


# --------------------------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------------------------
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def run_cmd(argv, timeout=10):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=REPO)   # the repo-relative paths it passes
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"{type(e).__name__}: {e}"


class Checks:
    """PASS / WARN / FAIL lines, printed as they are made, kept for meta.yaml."""

    def __init__(self):
        self.rows = []

    def add(self, name, verdict, detail, fix=""):
        self.rows.append({"check": name, "verdict": verdict, "detail": detail, "fix": fix})
        print(f"{verdict:4s}  {name}: {detail}" + (f"\n      -> {fix}" if fix and verdict != "PASS" else ""), flush=True)

    @property
    def failed(self):
        return [r for r in self.rows if r["verdict"] == "FAIL"]


# --------------------------------------------------------------------------------------------------------------------
# the flight's camera, resolved by the flight's own parser (in a child: the parser's imports and its parameter overrides stay out of this process)
# --------------------------------------------------------------------------------------------------------------------
def _resolve_child(run_file):
    os.chdir(REPO)
    from seqlib import run_file as rf
    pl = rf.plan(launch="drone", run=run_file)
    sys.path.insert(0, os.path.join(REPO, "flight_client"))        # the parser's own modules (params, aigp, drone_identity)
    from seqlib.args import parse_args
    a = parse_args(list(pl["argv"]))
    cam = slog.flight_camera(a.camera_cfg, a.camera_fps)
    out = {
        "run_file": run_file, "argv": list(pl["argv"]), "drone": a.drone,
        "camera": cam,
        "camera_sources": {
            "built_in": "sysid_logger.DEFAULTS['camera']",
            "sysid_logger_yaml": os.path.relpath(slog.DEFAULT_CONFIG, REPO),
            "autonomy_yaml": a.config_used and os.path.relpath(a.config_used, REPO),
            "autonomy_yaml_camera": a.camera_cfg or {},
            "camera_fps_from_run": a.camera_fps,
            "function": "sysid_logger.flight_camera (tools/ros2/bundle.py's vision.camera)",
        },
        "camera_tilt_planned_deg": getattr(a, "camera_tilt_planned_deg", None),
        "profile": a.profile_used, "run_config": a.run_config_used, "run_file_used": a.run_file_used,
        "fc_dump": getattr(a, "fc_dump", None),
        "layers": [{k: L.get(k) for k in ("label", "path", "sha256")} for L in (pl.get("run") or {}).get("layers") or []],
    }
    sys.stdout.write("\nFLIGHT_CAMERA_JSON " + json.dumps(out, default=str) + "\n")


def resolve_run_record(run_file):
    """(resolved_run dict, None) or (None, why): the run file resolved as a flight launch's is (tools/ros2/bundle.py's bundle in
    seqlib.run_file.resolved_run, the content of resolved_run.json). In a child of its own: the parse of a run file sets the
    parameters once per process."""
    import tempfile
    from seqlib import run_file as rf
    with tempfile.TemporaryDirectory(prefix="manual_flight_bundle_") as d:
        out = os.path.join(d, "bundle.json")
        rc, text = run_cmd([sys.executable, "-s", os.path.join(REPO, "tools", "ros2", "bundle.py"), "--run", run_file, "--out", out],
                           timeout=180)
        if rc != 0 or not os.path.isfile(out):
            return None, "the bundle did not resolve (rc %s): %s" % (rc, " | ".join((text or "").strip().splitlines()[-3:]))
        with open(out, encoding="utf-8") as f:
            return rf.resolved_run(json.load(f)), None


def resolve_flight(run_file):
    """(dict, None) or (None, why)."""
    rc, out = run_cmd([sys.executable, "-s", os.path.abspath(__file__), "--resolve-flight-camera", run_file], timeout=120)
    m = re.search(r"^FLIGHT_CAMERA_JSON (.*)$", out or "", re.M)
    if rc != 0 or not m:
        tail = "\n".join((out or "").strip().splitlines()[-6:])
        return None, f"the run file did not resolve (rc {rc}):\n{tail}"
    return json.loads(m.group(1)), None


# --------------------------------------------------------------------------------------------------------------------
# the board: who holds the port or the camera, its power mode and clocks
# --------------------------------------------------------------------------------------------------------------------
def processes():
    """[(pid, cmdline)] of every other process this user can read."""
    out = []
    me = os.getpid()
    for pid in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        except OSError:
            continue
        if cmd:
            out.append((int(pid), cmd))
    return out


def port_holders(port):
    """[(pid, cmdline)] of processes with the port open (/proc/<pid>/fd), and how many processes could not be read."""
    try:
        target = os.path.realpath(port)
    except OSError:
        return [], 0
    held, unreadable = [], 0
    for pid, cmd in processes():
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            unreadable += 1
            continue
        for fd in fds:
            try:
                if os.readlink(f"/proc/{pid}/fd/{fd}") == target:
                    held.append((pid, cmd))
                    break
            except OSError:
                pass
    return held, unreadable


def board_facts(base_dir):
    """The board as it records: power mode, clocks, temperatures, software. Read only; nothing is changed."""
    from seqlib import launch_record as lr
    facts = {"system": lr.system_facts()}
    rc, nv = run_cmd(["nvpmodel", "-q"])
    m = re.search(r"NV Power Mode:\s*(\S+)", nv or "")
    facts["power_mode"] = m.group(1) if (rc == 0 and m) else None
    facts["nvpmodel_q"] = (nv or "").strip()[:400] if rc == 0 else None
    for gpu in sorted(glob.glob("/sys/devices/platform/*gpu*/devfreq/*/cur_freq"))[:1]:
        facts["gpu_clock_hz"] = read_text(gpu)
        facts["gpu_clock_max_hz"] = read_text(gpu.replace("cur_freq", "max_freq"))
    cpus = sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"))
    facts["cpu_clock_khz"] = {p.split("/")[5]: read_text(p) for p in cpus} or None
    facts["cpu_clock_max_khz"] = read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq")
    temps = {}
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        t = read_text(os.path.join(z, "temp"))
        if t and t.lstrip("-").isdigit():
            temps[read_text(os.path.join(z, "type")) or os.path.basename(z)] = int(t) / 1000.0
    facts["temperatures_c"] = temps or None
    facts["hostname"] = os.uname().nodename if hasattr(os, "uname") else None
    try:
        du = shutil.disk_usage(base_dir)
        facts["disk"] = {"dir": base_dir, "free_gb": round(du.free / 1e9, 2), "total_gb": round(du.total / 1e9, 2)}
    except OSError:
        pass
    return facts


def drone_name_file():
    try:
        sys.path.insert(0, os.path.join(REPO, "flight_client"))
        import drone_identity
        return drone_identity.file_name()
    except Exception:          # noqa: BLE001
        t = read_text(os.path.expanduser("~/.drone_name"))
        return t.lower() if t else None


def code_snapshot(config_paths):
    """{relative name: bytes} of every recorder source that is running now (the modules loaded from beside this file)
    and the settings files; and the code record (git commit and diff hash, or the pushed code_revision.json)."""
    files = {}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f and f.endswith(".py") and os.path.abspath(f).startswith(HERE + os.sep):
            files[os.path.relpath(os.path.abspath(f), HERE)] = open(f, "rb").read()
    for p in config_paths:
        if p and os.path.exists(p):
            files[os.path.basename(p)] = open(p, "rb").read()
    try:
        from seqlib import launch_record as lr
        rec = lr.code_record(REPO)
        rec.pop("modules", None)
    except Exception as e:     # noqa: BLE001
        rec = {"error": f"{type(e).__name__}: {e}"}
    diff = b""
    if rec.get("source") == "git at launch" and rec.get("dirty"):
        diff, _ = _git_diff()
    return files, rec, diff


def _git_diff():
    try:
        r = subprocess.run(["git", "-C", REPO, "diff", "HEAD", "--binary"], capture_output=True, timeout=60)
        return r.stdout, None
    except (OSError, subprocess.SubprocessError) as e:
        return b"", str(e)


# --------------------------------------------------------------------------------------------------------------------
# the command
# --------------------------------------------------------------------------------------------------------------------
def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", help="run folder suffix (manual_flight.yaml name: manual)")
    ap.add_argument("--run", metavar="RUN_FILE", help="another committed run file (default manual_flight.yaml run_file: "
                    "runs/planned/manual.yaml, the camera 0 deg up); the camera tilt, drone and camera settings are the file's")
    ap.add_argument("--check", action="store_true", help="run the checks, print them, and exit (nothing recorded)")
    ap.add_argument("--out", help="where the run folders go (sysid_logger.yaml output.dir: ~/flightlogs)")
    ap.add_argument("--port", help="the MSP port (sysid_logger.yaml link.port: /dev/ttyTHS1)")
    ap.add_argument("--config", default=DEFAULT_CONFIG, help=f"this command's settings (default {DEFAULT_CONFIG})")
    ap.add_argument("--camera-test", action="store_true", help="tests: a test pattern at the flight's size instead of the camera")
    ap.add_argument("--duration", type=float, help="tests: stop after this many seconds of waiting/recording")
    ap.add_argument("--resolve-flight-camera", metavar="RUN_FILE", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def load_config(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return yaml.safe_load(text) or {}, text


def check_processes(chk, mc, port):
    pats = [re.compile(p) for p in mc["busy_processes"]]
    busy = [(pid, cmd) for pid, cmd in processes() if any(p.search(cmd) for p in pats)]
    if busy:
        chk.add("nothing else on the port or the camera", "FAIL",
                "; ".join(f"pid {pid}: {cmd[:110]}" for pid, cmd in busy[:5]),
                "stop it first (Ctrl-C in its terminal, or `kill PID`); the ROS 2 stack, the sequence, another recorder "
                "or a camera viewer must not run while this records")
    else:
        chk.add("nothing else on the port or the camera", "PASS", "no ROS 2 graph, sequence, recorder or camera viewer running")
    active = []
    for svc in mc.get("busy_services") or []:
        rc, out = run_cmd(["systemctl", "is-active", svc], timeout=5)
        if rc == 0 and out.strip() == "active":
            active.append(svc)
    if active:
        chk.add("logger services", "FAIL", f"active: {', '.join(active)}", f"sudo systemctl stop {' '.join(active)}")
    held, _ = port_holders(port) if os.path.exists(port) else ([], 0)
    if held:
        chk.add("MSP port free", "FAIL", f"{port} is open in " + "; ".join(f"pid {p}: {c[:90]}" for p, c in held),
                "stop that process (Betaflight Configurator, a terminal, another script)")


def check_disk(chk, base, cam, mc):
    free = shutil.disk_usage(base).free
    rate = (int(cam.get("bitrate_kbps") or 0) * 125.0 if cam.get("enabled", True) else 0.0) + EST_RECORD_BYTES_S
    minutes = free / rate / 60.0
    need = float(mc["min_free_minutes"])
    detail = f"{free / 1e9:.1f} GB free in {base}: ~{minutes:.0f} min of recording at {rate / 1e6:.2f} MB/s"
    if minutes >= need:
        chk.add("disk", "PASS", detail)
    else:
        chk.add("disk", "FAIL", detail + f" (need {need:g} min)",
                "pull the old runs to the laptop (./sync-drone.sh DRONE pull) and delete them from the board")


def check_fc(chk, logger, mc):
    port = logger.cfg["link"]["port"]
    try:
        logger.connect()
    except SystemExit as e:
        text = str(e)
        if "lock" in text or "busy" in text.lower() or "Resource temporarily unavailable" in text:
            chk.add("FC answers", "FAIL", f"{port} is held by another process: {text.splitlines()[0]}",
                    "stop whatever has the port open (the ROS 2 graph, the sequence, Configurator, another recorder)")
        elif text.startswith("cannot open"):
            chk.add("FC answers", "FAIL", text.splitlines()[0],
                    "check the cable and the UART (msp/setup_jetson_uart.sh --apply once per board)")
        else:
            chk.add("FC answers", "FAIL", text.splitlines()[0],
                    "battery plugged in? TX/RX/GND wired, MSP on that UART in the Ports tab, link.baud = the port's baud")
        return False
    fc = logger.identity
    chk.add("FC answers", "PASS", f"{fc.get('variant')} {fc.get('fc_version')} on {fc.get('board')}, craft "
            f"'{fc.get('craft_name') or ''}', uid {fc.get('uid')}, MSP API {fc.get('api_version')} on {port}")
    logger.snapshot_config()
    st_raw = None
    for _ in range(3):
        try:
            st_raw = logger.link.request(msp.MSP_STATUS, timeout=0.3, retries=1)
            break
        except (slog.MSPTimeout, slog.MSPError):
            pass
    st = slog.make_status_decoder(logger.arm_bit, logger.box_names)(st_raw)[1] if st_raw else None
    if st is None:
        chk.add("FC disarmed", "FAIL", "no MSP_STATUS reply", "check the link")
        return False
    cols = slog.STATUS_COLS
    status = dict(zip(cols, st))
    if status["armed"]:
        chk.add("FC disarmed", "FAIL", f"the FC is ARMED (modes {status['modes'] or '-'})",
                "the pilot disarms; then start this again (a flight's folder starts at the arm, with the pad before it)")
        return False
    blockers = status.get("arming_disable_reasons") or "none"
    chk.add("FC disarmed", "PASS", f"disarmed; modes {status['modes'] or '-'}; arming blocked by: {blockers}")
    df = (logger.config or {}).get("dataflash")
    if df and df.get("supported") and df.get("total_bytes"):
        frac = df["used_bytes"] / df["total_bytes"]
        detail = f"blackbox flash {df['used_bytes'] / 1e6:.1f} of {df['total_bytes'] / 1e6:.1f} MB used"
        if frac > float(mc["blackbox_used_warn_frac"]):
            chk.add("blackbox flash", "WARN", detail, "erase it before this pack (Configurator, Blackbox tab: Erase flash), "
                    "or the kHz record of this flight stops when it fills")
        else:
            chk.add("blackbox flash", "PASS", detail)
    else:
        chk.add("blackbox flash", "WARN", "no flash summary from the FC", "the blackbox may not be recording")
    return True


def check_streams(chk, logger, mc):
    logger.build_streams()
    ok = True
    for s in logger.streams:
        got, why = None, "no reply"
        for _ in range(int(mc["stream_retries"])):
            try:
                p = logger.link.request(s.cmd, timeout=0.2, retries=0)
                got = s.decode(p)
                if got is not None:
                    break
                why = f"a reply it could not decode ({len(p)} bytes)"
            except slog.MSPError as e:
                why = f"rejected by the FC ({e})"
                break
            except slog.MSPTimeout:
                why = "no reply"
        if got is None:
            ok = False
            chk.add(f"stream {s.name}", "FAIL", f"MSP command {s.cmd}: {why}",
                    FIX.get(s.name, "check the FC firmware and the link") + "; every stream is recorded, so this must answer")
        else:
            cols, vals = got
            sample = ", ".join(f"{c}={v}" for c, v in list(zip(cols, vals))[:4])
            rate = "every free tick" if s.filler else f"{s.hz:g} Hz"
            chk.add(f"stream {s.name}", "PASS", f"replies ({rate}): {sample}")
    return ok


def check_camera(chk, logger, mc, cam):
    if not cam.get("enabled", True):
        chk.add("camera", "FAIL", "the flight's camera section says enabled: false", "a manual flight records the camera")
        return False
    logger.start_camera(attempts=3, background=False)
    c = logger.camera
    if c is None:
        why = "; ".join(d for _, e, d in logger.events.items if e.startswith("camera"))[-300:] or "did not start"
        chk.add("camera", "FAIL", why, "nothing else may hold the camera; check the ribbon and sensor-id; "
                "sudo systemctl restart nvargus-daemon")
        return False
    t_end = time.monotonic() + float(mc["camera_wait_s"])
    while c.frames == 0 and time.monotonic() < t_end:
        time.sleep(0.1)
    f0, t0 = c.frames, time.monotonic()
    time.sleep(1.0)
    fps = (c.frames - f0) / (time.monotonic() - t0)
    want = float(cam["fps"]) * float(mc["camera_min_fps_frac"])
    detail = (f"{fps:.1f} fps of {cam['fps']} at {cam['width']}x{cam['height']}"
              + (" (TEST PATTERN)" if logger.camera_test else "") + f", argus_props: {cam.get('argus_props') or 'auto'}")
    if fps >= want:
        chk.add("camera", "PASS", detail)
        return True
    chk.add("camera", "FAIL", detail, "frames are not arriving: check the camera, then start again")
    return False


def print_flight(run_dir, rep, logger, mc):
    if not rep:
        print(f"== flight recorded: {run_dir} (no summary)", flush=True)
        return
    v = rep.get("video")
    problems = []
    rates = []
    for name, s in rep["streams"].items():
        flag = ""
        if s["disabled"] or (s["expected_hz"] > 0 and s["hz"] < 0.8 * s["expected_hz"]):
            flag = "!"
            problems.append(f"{name} at {s['hz']:.1f} Hz of {s['expected_hz']:.0f}" + (f" ({s['disabled']})" if s["disabled"] else ""))
        rates.append(f"{name} {s['hz']:.1f}{flag}")
    if v is None:
        problems.append("NO VIDEO")
    if rep.get("dropped_records"):
        problems.append(f"{rep['dropped_records']} records dropped")
    if rep.get("writer_error"):
        problems.append(f"log writer error: {rep['writer_error']}")
    print(f"\n== flight {os.path.basename(run_dir)}: {rep['duration_s']:.1f} s (armed {rep['armed_s']:.1f} s), "
          + (f"camera {v['frames']} frames ({v['preroll_frames']} pre-roll, {v['not_written']} not written, {v['mb']:.0f} MB)"
             if v else "camera NOT RECORDED")
          + f", {rep.get('dropped_records', 0)} dropped records", flush=True)
    print("   achieved Hz: " + "  ".join(rates), flush=True)
    if problems:
        print("   PROBLEMS: " + "; ".join(problems), flush=True)
    try:
        p = logger.link.request(70, timeout=0.3, retries=1) if logger.link is not None else None
        df = slog.decode_dataflash_summary(p) if p else None
        if df and df.get("total_bytes"):
            frac = df["used_bytes"] / df["total_bytes"]
            print(f"   blackbox flash {df['used_bytes'] / 1e6:.1f} of {df['total_bytes'] / 1e6:.1f} MB used"
                  + (" -- erase it before the next pack" if frac > float(mc["blackbox_used_warn_frac"]) else ""), flush=True)
    except Exception:          # noqa: BLE001  (a report line; the FC may be off already)
        pass
    print(f"   in {run_dir}\n{READY}", flush=True)


def write_run_extras(run_dir, extras):
    """The per-flight copies: the code that ran, the saved FC dump, the drone's calibration."""
    code = os.path.join(run_dir, "code")
    os.makedirs(code, exist_ok=True)
    sums = []
    for name, data in sorted(extras["code_files"].items()):
        dst = os.path.join(code, name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(data)
        sums.append(f"{sha256_bytes(data)}  {name}")
    with open(os.path.join(code, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(sums) + "\n")
    with open(os.path.join(code, "code_revision.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(extras["code_record"], f, indent=1, default=str)
    if extras.get("code_diff"):
        with open(os.path.join(code, "uncommitted.diff"), "wb") as f:
            f.write(extras["code_diff"])
    if extras.get("resolved_run"):
        with open(os.path.join(run_dir, "resolved_run.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(extras["resolved_run"], f, indent=1)
            f.write("\n")
    if extras.get("fc_dump_dir") and os.path.isdir(extras["fc_dump_dir"]):
        shutil.copytree(extras["fc_dump_dir"], os.path.join(run_dir, "fc_dump_saved"), dirs_exist_ok=True)
    if extras.get("intrinsics") and os.path.exists(extras["intrinsics"]):
        shutil.copy2(extras["intrinsics"], os.path.join(run_dir, "camera_intrinsics.json"))


def main(argv=None, stop=None):
    args = parse_args(argv)
    if args.resolve_flight_camera:
        _resolve_child(args.resolve_flight_camera)
        return 0
    mcfg, mtext = load_config(args.config)
    mc = mcfg["checks"]
    print(f"manual_flight: {args.config} (sha256 {sha256_bytes(mtext.encode())[:12]})", flush=True)

    # -- the recorder's settings: sysid_logger.yaml's defaults (every stream), one folder per flight --------------------
    sargv = ["--config", slog.DEFAULT_CONFIG, "--armed-only", "--name", args.name or mcfg["name"],
             "--preroll-s", str(mcfg["preroll_s"])]
    if args.out:
        sargv += ["--out", args.out]
    if args.port:
        sargv += ["--port", args.port]
    cfg = slog.load_settings(slog.DEFAULT_CONFIG, slog.parse_args(sargv))
    cfg["output"]["stop_delay_s"] = float(mcfg["stop_delay_s"])
    base = os.path.expanduser(cfg["output"]["dir"])
    os.makedirs(base, exist_ok=True)
    chk = Checks()

    # -- 1 nothing else running --------------------------------------------------------------------------------------
    check_processes(chk, mc, cfg["link"]["port"])

    # -- 2 the flight's camera ---------------------------------------------------------------------------------------
    run_file = args.run or mcfg["run_file"]
    run_path = run_file if os.path.isabs(run_file) else os.path.join(REPO, run_file)
    run_text, resolved, resolved_why = "", None, None
    if not os.path.isfile(run_path):
        chk.add("the run file", "FAIL", f"{run_file} is not a file (relative to {REPO})",
                "name a committed run file (runs/planned/manual.yaml is the default); push this checkout to the board "
                "(./sync-drone.sh DRONE push) if it is new")
        flight, why = None, "no such run file"
    else:
        run_text = open(run_path, encoding="utf-8", newline="").read()
        chk.add("the run file", "PASS", f"{run_file} (sha256 {sha256_bytes(run_text.encode())[:12]}; "
                f"{'--run' if args.run else 'manual_flight.yaml run_file'})")
        flight, why = resolve_flight(run_file)
        resolved, resolved_why = resolve_run_record(run_file) if flight else (None, None)
        if flight and resolved is None:      # the camera does not depend on it: said, and recorded
            chk.add("the resolved run", "WARN", resolved_why, "meta.yaml carries the run file's content and layers without it")
    if flight is None:
        chk.add("the flight's camera settings", "FAIL", f"{run_file}: {why}",
                "push this checkout to the board (./sync-drone.sh DRONE push): the run file, runs/ and flight_client/ "
                "must be there; the camera is never guessed")
        cam = dict(cfg["camera"])
    else:
        cam = {k: v for k, v in flight["camera"].items() if k not in ("tap", "tap_width", "test_source")}
        cfg["camera"].update(cam)
        chk.add("the flight's camera settings", "PASS",
                f"{cam['width']}x{cam['height']} @ {cam['fps']} fps, {cam['bitrate_kbps']} kbit/s, "
                f"argus_props {cam.get('argus_props') or 'auto'} (from {run_file}: drone {flight['drone']})")

    # -- 3 disk ------------------------------------------------------------------------------------------------------
    check_disk(chk, base, cfg["camera"], mc)

    # -- the drone and the tilt (recorded; a mismatch is said) -------------------------------------------------------
    board_name = drone_name_file()
    run_drone = flight and flight.get("drone")
    if board_name and run_drone and board_name != run_drone:
        chk.add("drone", "WARN", f"this board is {board_name} (~/.drone_name) but {run_file} is {run_drone}'s",
                "the camera settings are the run file's; say so to the team if this is not Gollum")
    else:
        chk.add("drone", "PASS" if board_name else "WARN", f"{board_name or 'unnamed board (no ~/.drone_name)'}; run file's: {run_drone}",
                "" if board_name else "./sync-drone.sh DRONE name, once per board")
    planned = flight and flight.get("camera_tilt_planned_deg")
    tilt = {"deg": planned, "source": f"{run_file} (camera_tilt_planned_deg)",
            "note": "the camera's mount as the run file says it; not measured here (the replay measures the pad pitch from the "
                    "pre-roll, piloted_velocity.py, which takes this tilt from here)"}
    chk.add("camera tilt", "PASS" if planned is not None else "WARN",
            f"{planned:g} deg up, from {run_file}" if planned is not None else f"{run_file} sets no camera_tilt_planned_deg",
            "mount the camera at the run file's tilt, or start with --run FILE for the tilt it is mounted at")

    # -- 4 FC, streams, camera ---------------------------------------------------------------------------------------
    stop = threading.Event() if stop is None else stop
    logger = slog.FlightLogger(cfg, stop, camera_test=args.camera_test)
    fc_ok = not chk.failed and check_fc(chk, logger, mc)
    streams_ok = fc_ok and check_streams(chk, logger, mc)
    cam_ok = streams_ok and check_camera(chk, logger, mc, cfg["camera"])

    facts = board_facts(base)
    pm = facts.get("power_mode")
    print(f"INFO  board: power mode {pm or 'unknown (no nvpmodel)'}, GPU {facts.get('gpu_clock_hz') or '-'} Hz, "
          f"{facts.get('system', {}).get('l4t_release') or 'no L4T'}; recorded in each meta.yaml", flush=True)

    if chk.failed or not cam_ok:
        if not chk.failed:
            chk.add("checks", "FAIL", "stopped before every check ran")
        print(f"\nNOT RECORDING: {len(chk.failed)} check(s) failed; fix them and start again.", flush=True)
        logger.close()
        return 2
    if args.check:
        print("\nALL CHECKS PASS (--check: nothing recorded)", flush=True)
        logger.close()
        return 0

    # -- what every flight's meta.yaml and folder get -----------------------------------------------------------------
    files, rec, diff = code_snapshot([args.config, slog.DEFAULT_CONFIG, run_path])
    drone = run_drone or board_name
    fc_dump_dir = os.path.join(HERE, "fc_config", drone, flight["fc_dump"]) if drone and flight.get("fc_dump") else None
    run_rec = {"path": run_file, "sha256": sha256_bytes(run_text.encode()), "content": run_text,
               "chosen_by": "--run" if args.run else f"{os.path.relpath(args.config, REPO)} run_file",
               "layers": flight.get("layers"), "argv": flight.get("argv"),
               "resolved_run_json": "resolved_run.json" if resolved else None,
               "resolved_run_sha256": (resolved or {}).get("bundle_sha256"), "resolved_run_error": resolved_why,
               "resolved_launch_args": (resolved or {}).get("launch_args"), "resolved_node_params": (resolved or {}).get("node_params"),
               "resolved_ros": (resolved or {}).get("ros")}
    extras = {"resolved_run": resolved, "code_files": files, "code_record": rec, "code_diff": diff, "fc_dump_dir": fc_dump_dir,
              "intrinsics": os.path.join(REPO, "calibration", drone, "camera_intrinsics.json") if drone else None}
    logger.extra_meta = {"recording": {
        "command": "manual_flight.py", "argv": sys.argv if argv is None else ["manual_flight.py"] + list(argv),
        "settings_file": os.path.relpath(args.config, REPO), "settings_sha256": sha256_bytes(mtext.encode()), "settings": mcfg,
        "run_file": run_rec, "flight": flight, "camera_used": cfg["camera"], "camera_test_pattern": bool(args.camera_test),
        "drone": {"board": board_name, "run_file": run_drone}, "camera_tilt": tilt,
        "checks": chk.rows, "board": facts, "code": {k: v for k, v in rec.items()},
        "code_files_sha256": {k: sha256_bytes(v) for k, v in files.items()},
        "fc_dump_saved": fc_dump_dir and os.path.relpath(fc_dump_dir, REPO),
        "blackbox": "the kHz gyro, motor and RPM record is Betaflight's blackbox on the FC's 16 MB SPI flash (2 kHz); "
                    "the team erases it before every pack; pair it with pair_blackbox.py (blackbox_pairing.md)",
    }}
    flights = []

    def on_closed(run_dir, rep):
        try:
            write_run_extras(run_dir, extras)
        except Exception as e:     # noqa: BLE001
            print(f"WARNING: {run_dir}: the code / dump copies were not written: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        flights.append(run_dir)
        print_flight(run_dir, rep, logger, mc)

    logger.on_run_closed = on_closed

    def on_signal(signum, _frame):
        stop.set()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, on_signal)
        except ValueError:          # not the main thread (tests)
            pass
    print(f"\nrecording every stream: " + ", ".join(
        f"{s.name} {'fill' if s.filler else f'{s.hz:g}'}" for s in logger.streams)
        + f" Hz; one folder per flight in {base} with {cfg['output']['preroll_s']:g} s before the arm", flush=True)
    print(READY, flush=True)
    logger.serve(duration=args.duration)
    print(f"\nmanual_flight: stopped; {len(flights)} flight(s) recorded" + (":" if flights else "."), flush=True)
    for d in flights:
        print(f"   {d}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
