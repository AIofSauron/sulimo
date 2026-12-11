#!/usr/bin/env python3
"""manual_flight.py against the fake Betaflight (fake_betaflight.py): no hardware, no pty.

    python3 onboard/test_manual_flight.py

1. The bare command's settings: manual_flight.yaml + sysid_logger.yaml give every stream, one folder per flight with a
   10 s pre-roll, the flight's camera from runs/planned/manual.yaml (camera 0 deg up; the function the ROS 2 bundle uses); --run names
   another committed run file; there is no tilt flag.
2. A whole session (the camera is a test pattern at the flight's size, through the real GStreamer path; SKIP without
   GStreamer): checks PASS, two flights -> two folders, each with every stream, the pre-roll before its arm, the video,
   meta.yaml's `recording` (settings, the run file's path/sha256/content, camera and its sources, tilt 0, checks, board, code)
   and resolved_run.json, code/, fc_dump_saved/; the
   achieved rates; and every MSP command the fake FC was sent is a GET (read-only).
3. The checks fail plainly, record nothing and exit 2: the port held by another process, the FC silent, the FC armed,
   a stream the FC rejects, a process that would fight for the port.
Exits non-zero on any failure. No environment variable is read.
"""
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "msp"))

import yaml  # noqa: E402

import msp  # noqa: E402
import fake_betaflight as fb  # noqa: E402
import manual_flight as mf  # noqa: E402
import sysid_logger as slog  # noqa: E402
import topic_log  # noqa: E402

msp.serial.Serial = fb.FakeSerial
fails = []
# The machine running the tests may have its own ROS 2 graph or recorder up (a replay in WSL): the busy-process check
# sees only the processes a test starts, so the result does not depend on what else runs here.
REAL_PROCESSES = mf.processes
TEST_PIDS = set()
mf.processes = lambda: [(pid, cmd) for pid, cmd in REAL_PROCESSES() if pid in TEST_PIDS]


def chk(cond, label, extra=""):
    print(("PASS " if cond else "FAIL ") + label + (f"  {extra}" if extra else ""), flush=True)
    if not cond:
        fails.append(label)


def run(argv, stop=None):
    """manual_flight.main(argv) with its output captured: (rc, text)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            rc = mf.main(argv, stop=stop)
        except SystemExit as e:
            rc = e.code
    return rc, buf.getvalue()


def topics_of(path):
    out = {}
    for r in topic_log.iter_records(path):
        if r["type"] == "data":
            out.setdefault(r["topic"], []).append((r["timestamp_ns"] / 1e9, dict(zip(r["fields"], r["values"]))))
    return out


EVERY = {"fc_imu", "fc_attitude", "fc_rc", "fc_motor", "fc_status", "fc_esc", "fc_battery", "fc_altitude"}

# 1. the bare command's settings -----------------------------------------------------------------------------------
a = mf.parse_args([])
mcfg, _ = mf.load_config(a.config)
cfg = slog.load_settings(slog.DEFAULT_CONFIG, slog.parse_args(["--config", slog.DEFAULT_CONFIG]))
chk(a.config == mf.DEFAULT_CONFIG and not (a.name or a.out or a.port or a.camera_test or a.check or a.duration or a.run),
    "bare command: no flag is needed (every one optional)")
chk(mcfg["run_file"] == "runs/planned/manual.yaml" and mcfg["name"] == "manual" and mcfg["preroll_s"] >= 10,
    "bare command: the flight's run file, folders NNNN_manual, >= 10 s pre-roll", (mcfg["run_file"], mcfg["name"], mcfg["preroll_s"]))
on = {k for k, v in cfg["poll"]["streams"].items() if v}
chk({f"fc_{k}" for k in on} == EVERY, "bare command: every stream the airframe has is on (gps off: no GPS on Gollum)", sorted(on))
chk(cfg["link"]["port"] == "/dev/ttyTHS1" and cfg["output"]["dir"] == "~/flightlogs", "bare command: the board's MSP UART, ~/flightlogs")
flight, why = mf.resolve_flight(mcfg["run_file"])
chk(flight is not None, "the flight's camera resolves from the run file (seqlib.run_file + start_sequence.parse_args)", why)
if flight:
    want = slog.flight_camera(None, 0)
    chk(all(flight["camera"][k] == want[k] for k in ("width", "height", "fps", "bitrate_kbps", "argus_props", "sensor_id", "flip")),
        "the flight's camera = sysid_logger.flight_camera (today sysid_logger.yaml's: nothing overrides it)",
        {k: flight["camera"][k] for k in ("width", "height", "fps", "argus_props")})
    chk(flight["drone"] == "gollum" and flight["camera_tilt_planned_deg"] == 0.0 and flight["fc_dump"],
        "manual.yaml: the drone, the camera tilt 0 and the FC dump are read", (flight["drone"], flight["camera_tilt_planned_deg"], flight["fc_dump"]))
    rr, rr_why = mf.resolve_run_record(mcfg["run_file"])
    chk(rr and rr["bundle"]["camera_tilt"]["planned_deg"] == 0.0 and "traj_loop21_yaw_tilt00.csv" in rr["bundle"]["camera_tilt"]["table"],
        "manual.yaml: resolved as a flight launch's is (resolved_run: tilt 0, its tilt-0 table)", rr_why)
    course, _ = mf.resolve_flight("runs/planned/ml_gsc_course.yaml")
    chk(course and course["camera_tilt_planned_deg"] == 25.0 and course["camera"] == flight["camera"],
        "--run: another run file (ml_gsc_course.yaml) resolves with its own tilt 25 and the same camera")
    chk(not hasattr(a, "camera_tilt_deg"), "there is no --camera-tilt-deg: the run file is the one source")
src = open(os.path.join(os.path.dirname(HERE), "tools", "ros2", "bundle.py"), encoding="utf-8").read()
chk("slog.flight_camera(a.camera_cfg, a.camera_fps)" in src, "the ROS 2 bundle takes vision.camera from the same function")

have_gst = False
try:
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    Gst.init(None)
    have_gst = all(Gst.ElementFactory.find(e) for e in ("videotestsrc", "appsink", "appsrc", "matroskamux", "x264enc"))
except Exception:      # noqa: BLE001
    have_gst = False


def short_config(tmp, **over):
    """manual_flight.yaml with a short pre-roll and stop delay, so the session fits a test."""
    d = dict(mcfg, **over)
    p = os.path.join(tmp, "manual_flight.yaml")
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(d, f)
    return p


# 2. a whole session ------------------------------------------------------------------------------------------------
if not have_gst:
    print("SKIP the recorded session: no GStreamer with videotestsrc + x264enc here (the camera check would FAIL by design)")
else:
    tmp = tempfile.mkdtemp(prefix="manual_flight_test_")
    cfg_p = short_config(tmp, preroll_s=1.0, stop_delay_s=0.3)
    # seconds after the link opens; the checks (FC, streams, camera's 1 s fps) take ~2-3 s before READY
    fb.FakeFC.ARM_WINDOWS = [(5.0, 8.0), (9.5, 11.0)]
    fb.FakeFC.esc_telemetry = True
    fb.FakeFC.log = []
    t_start = time.monotonic()
    rc, out = run(["--config", cfg_p, "--port", "FAKE", "--out", tmp, "--camera-test", "--duration", "10.5"])
    print(out)
    chk(rc == 0, "session: exits 0", rc)
    chk(re.search(r"^PASS +camera:", out, re.M) and re.search(r"^PASS +FC disarmed:", out, re.M)
        and all(re.search(rf"^PASS +stream {s[3:]}:", out, re.M) for s in EVERY), "session: every check PASS (FC, each stream, camera)")
    chk(mf.READY in out and out.index(mf.READY) > out.index("camera:"), "session: RECORDING READY printed after the checks")
    runs = sorted(d for d in os.listdir(tmp) if d.endswith("_manual"))
    chk(len(runs) == 2, "session: two flights -> two folders NNNN_manual", runs)
    chk(out.count("\n== flight ") == 2 and "achieved Hz: imu" in out, "session: a summary printed after each disarm")
    rates = {}
    for i, d in enumerate(runs):
        rd = os.path.join(tmp, d)
        files = set(os.listdir(rd))
        chk({"flight.aigplog", "camera.mkv", "meta.yaml", "summary.md", "blackbox_pairing.md", "code", "fc_dump_saved",
             "camera_intrinsics.json"} <= files, f"flight {i + 1}: log, video, meta, summary, code/, saved dump, intrinsics", sorted(files))
        tp = topics_of(os.path.join(rd, "flight.aigplog"))
        chk(EVERY <= set(tp) and "camera_frame" in tp, f"flight {i + 1}: every stream and the camera frames recorded", sorted(tp))
        ev = {r["event"]: t for t, r in tp.get("event", [])}
        imu = tp.get("fc_imu", [])
        if imu and "armed" in ev:
            # 1 s, or back to the video's keyframe before it (one a second): the records start with the file
            chk(0.7 <= ev["armed"] - imu[0][0] <= 2.3, f"flight {i + 1}: 1-2 s pre-roll of FC records before the arm",
                f"{ev['armed'] - imu[0][0]:.2f} s")
            frames = tp.get("camera_frame", [])
            chk(frames and ev["armed"] - frames[0][0] >= 0.7, f"flight {i + 1}: video starts before the arm",
                f"{ev['armed'] - frames[0][0]:.2f} s" if frames else None)
        if i == 0 and imu:
            span = imu[-1][0] - imu[0][0]
            rates = {k[3:]: len(v) / span for k, v in tp.items() if k in EVERY}
        meta = yaml.safe_load(open(os.path.join(rd, "meta.yaml"), encoding="utf-8"))
        R = meta.get("recording") or {}
        chk(R.get("settings_sha256") and R.get("flight", {}).get("run_file") == mcfg["run_file"]
            and R.get("camera_used", {}).get("width") == flight["camera"]["width"]
            and R.get("camera_used", {}).get("argus_props") == flight["camera"]["argus_props"]
            and R.get("camera_tilt", {}).get("deg") == 0.0 and R.get("checks") and R.get("board")
            and R.get("run_file", {}).get("path") == "runs/planned/manual.yaml"
            and R["run_file"].get("sha256") == hashlib.sha256(open(os.path.join(REPO, "runs", "planned", "manual.yaml"), "rb").read()).hexdigest()
            and "camera_tilt_planned_deg: 0" in R["run_file"].get("content", "")
            and (R.get("code", {}).get("head") or R.get("code", {}).get("source", "").startswith("none"))
            and R.get("drone", {}).get("run_file") == "gollum",
            # the commit (or, where git cannot read the checkout -- a Windows worktree seen from WSL -- the reason said)
            f"flight {i + 1}: meta.yaml recording: settings, flight camera, tilt, checks, board, code record", list(R))
        chk(meta["settings"]["camera"]["argus_props"] == flight["camera"]["argus_props"] and meta["run"]["armed_only"],
            f"flight {i + 1}: the recorder ran the flight's camera, one folder per flight")
        chk((meta.get("fc_config") or {}).get("dataflash", {}).get("total_bytes") == 16 * 1024 * 1024
            and "blackbox_config" in meta["fc_config_raw_hex"] and "mode_ranges" in meta["fc_config_raw_hex"],
            f"flight {i + 1}: the FC configuration snapshot includes the blackbox flash, modes and more")
        rr = os.path.join(rd, "resolved_run.json")
        chk(os.path.isfile(rr) and json.load(open(rr, encoding="utf-8"))["bundle_sha256"] == R["run_file"]["resolved_run_sha256"],
            f"flight {i + 1}: resolved_run.json beside meta.yaml, its sha256 recorded")
        code = set(os.listdir(os.path.join(rd, "code")))
        chk({"manual_flight.py", "sysid_logger.py", "manual_flight.yaml", "sysid_logger.yaml", "SHA256SUMS",
             "code_revision.json"} <= code and os.path.exists(os.path.join(rd, "code", "msp", "msp.py")),
            f"flight {i + 1}: code/ holds the recorder's sources that ran", sorted(code))
    print("achieved Hz on the fake FC (flight 1): " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(rates.items())))
    exp = {"rc": 20, "attitude": 10, "motor": 5, "status": 5, "esc": 5, "battery": 5, "altitude": 2}
    chk(rates and all(abs(rates.get(k, 0) - v) <= max(1.0, 0.15 * v) for k, v in exp.items()),
        "session: timed streams at their rates", rates)
    chk(rates and rates.get("imu", 0) >= 40, "session: IMU fills the rest (>= 40 Hz)", rates.get("imu"))
    sent = set(fb.FakeFC.log)
    chk(sent and not (sent & slog.MSP_NEVER_SENT) and msp.MSP_SET_RAW_RC not in sent,
        "read-only: every MSP command sent is a GET (no SET_RAW_RC, no write, erase, reboot)", sorted(sent))
    fb.FakeFC.esc_telemetry = False
    fb.FakeFC.ARM_WINDOWS = [(0.4, 0.9)]

# 3. the checks fail plainly and record nothing -----------------------------------------------------------------------


def fails_with(label, argv_extra, pattern, setup=None, teardown=None):
    tmp = tempfile.mkdtemp(prefix="manual_flight_fail_")
    if setup:
        setup()
    try:
        rc, out = run(["--config", short_config(tmp), "--port", "FAKE", "--out", tmp, "--camera-test", "--duration", "1"] + argv_extra)
    finally:
        if teardown:
            teardown()
    ok = rc == 2 and re.search(pattern, out, re.M) and "NOT RECORDING" in out and mf.READY not in out
    chk(ok and set(os.listdir(tmp)) <= {"manual_flight.yaml"}, f"check fails plainly, nothing recorded: {label}",
        out[-600:] if not ok else "")


fb.FakeFC.esc_telemetry = True
fb.FakeFC.ARM_WINDOWS = []                # never armed, unless a case arms it
fails_with("the MSP port held by another process", [], r"^FAIL +FC answers: FAKE is held by another process",
           setup=lambda: fb.FakeSerial.locked.add("FAKE"), teardown=lambda: fb.FakeSerial.locked.discard("FAKE"))
fails_with("the FC does not answer", [], r"^FAIL +FC answers: no MSP reply",
           setup=lambda: setattr(fb.FakeFC, "silent", True), teardown=lambda: setattr(fb.FakeFC, "silent", False))
fails_with("the FC is armed", [], r"^FAIL +FC disarmed: the FC is ARMED",
           setup=lambda: setattr(fb.FakeFC, "ARM_WINDOWS", [(0.0, 999.0)]), teardown=lambda: setattr(fb.FakeFC, "ARM_WINDOWS", []))
fails_with("a stream the FC rejects (esc without DShot telemetry)", [], r"^FAIL +stream esc: .*rejected",
           setup=lambda: setattr(fb.FakeFC, "esc_telemetry", False), teardown=lambda: setattr(fb.FakeFC, "esc_telemetry", True))
if os.path.isdir("/proc"):
    holder = []

    def start_holder():
        holder.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "/tmp/start_sequence.py"]))
        TEST_PIDS.add(holder[-1].pid)
        time.sleep(0.3)

    def stop_holder():
        for p in holder:
            p.kill()
            p.wait()
    fails_with("another process that would hold the port (the sequence)", [], r"^FAIL +nothing else on the port or the camera: pid \d+",
               setup=start_holder, teardown=stop_holder)
fb.FakeFC.esc_telemetry = False
fb.FakeFC.ARM_WINDOWS = [(0.4, 0.9)]

print("\n" + ("ALL PASS" if not fails else "FAILURES: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
