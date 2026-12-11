#!/usr/bin/env python3
"""The deterministic replay driver: the regression baseline of the stack that flew 0185, made and checked.

    python3 tools/replay/run.py list
    python3 tools/replay/run.py one replay gollum_0185 --out DIR     one case, in this process
    python3 tools/replay/run.py one fake course_hold --out DIR
    python3 tools/replay/run.py baseline [CASE ...]                  (re)write regression/baseline/
    python3 tools/replay/run.py check [CASE ...] [--keep DIR]        run again, compare, exit 1 on a diff
    python3 tools/replay/run.py check --native-fc [CASE ...]          the same with the FC link in C++
                                                                      (start_sequence --native-fc on)
    python3 tools/replay/run.py argv -- --fake ARGS...                any fake command line, console only
    python3 tools/replay/run.py one replay gollum_0185 --out DIR --frames-fed FILE
                                      ... and every frame handed to the detector, in order, as
                                      `t_cap,camera_frame` (tools/replay/v1pv2_frames.py --mode schedule)

Every case (tools/replay/cases.yaml) flies the unchanged start_sequence.py on the virtual clock
(vclock.py, harness.py): a recorded run's FC inputs and camera frames, or the fake FC and pilot.
What the sequence publishes is written as canonical files (golden.py). The C++ port's stages are
held to these files (docs/architecture/cpp-port-and-ros2.md, "Verification").

Run it under Linux with the system Python the board has (Ubuntu 22.04 / JetPack 6: python3.10,
numpy 1.21.5) as python3 -s, with the native modules built (native/build.sh). The
recorded runs are not in the repository: `--flightlogs DIR`, or `flightlogs:` in the repository's
local.yaml (tools/localcfg.py). No environment variable of ours is read.

The port's stages are switched on per run with --native-fc, --native-est, --native-ctl,
--native-det, --native-log, --native-cam and --native-seq (NATIVE below); they combine, and `--native-all` is every one.
"""
import argparse
import os
import random
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in ("onboard/msp", "onboard", "flight_client", "tools/replay", "tools"):
    _q = os.path.join(REPO, _p)
    if _q not in sys.path:
        sys.path.insert(0, _q)
CASES = os.path.join(HERE, "cases.yaml")
BASELINE = os.path.join(REPO, "regression", "baseline")

# The port's stages, each a start_sequence switch `--native-<name> on` held to the same baseline.
# `det` reaches the recorded replay only: the fakes fly without a detector (on --native eskf,
# which --native-det refuses).
NATIVE = (("fc", "the FC link in C++ (stage 1)"),
          ("est", "the estimator and the map fusion in C++ (stage 2)"),
          ("ctl", "the control laws in C++ (stage 3)"),
          ("det", "the detector's orchestration in C++ (stage 4; replay cases only)"),
          ("log", "the session's records in C++ (stage 5)"),
          ("cam", "the camera in C++ (stage 5): here, the recorded video decoded by the C++ image source"),
          ("seq", "the sequencer in C++ (stage 6)"))

# The detector's wall-clock budgets: with them on, its output depends on how fast this machine
# was on that frame (regression.md ran "budgets off" for the same reason).
BUDGETS_OFF = {"DET_V2_BUDGET_MS": 0.0, "DET_V2_OBSERVE_BUDGET_MS": 0.0, "VIS_OBSERVE_BUDGET_MS": 0.0}


def load_cases():
    import yaml
    with open(CASES, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def all_cases(c):
    return [("replay", n) for n in c.get("replay", {})] + [("fake", n) for n in c.get("fake", {})]


def find(c, name):
    for kind, n in all_cases(c):
        if n == name:
            return kind
    raise SystemExit(f"no case {name!r}; `run.py list` names them")


def video_first_frame(run_dir, case):
    """The camera frame camera.mkv begins at: the run's meta.json `video.first_frame`, which the
    case may repeat but never contradict. Never assumed: 0185 was replayed with 0 while its
    file begins at 30, and every picture reached the detector a second early
    (docs/testing/replay.md). A run without meta.json gets one from rebuild_meta.py, the
    offset measured by video_offset.py."""
    import json
    stated = (case.get("video") or {}).get("first_frame")
    meta = os.path.join(run_dir, "meta.json")
    have = None
    if os.path.exists(meta) and os.path.getsize(meta) > 0:
        with open(meta, encoding="utf-8") as fh:
            have = (json.load(fh).get("video") or {}).get("first_frame")
    if have is None and stated is None:
        raise SystemExit(f"{run_dir}: no video.first_frame -- no meta.json says which camera frame camera.mkv "
                         "begins at. Measure it (tools/replay/video_offset.py) and write the meta "
                         "(tools/replay/rebuild_meta.py --first-frame N --evidence ... --write)")
    if have is not None and stated is not None and int(have) != int(stated):
        raise SystemExit(f"{run_dir}: meta.json says video.first_frame {have}, cases.yaml {stated}")
    return int(have if have is not None else stated)


def flightlogs_dir(arg):
    import localcfg                       # tools/localcfg.py: --flightlogs, else local.yaml's `flightlogs:`
    return os.path.expanduser(localcfg.flightlogs(arg))


def environment():
    """What the numbers were computed on: a baseline holds only against the same numpy and
    the same native modules' sources (bit identity is per platform, test_eskf15_native.py)."""
    import platform
    import numpy as np
    try:
        release = platform.freedesktop_os_release().get("PRETTY_NAME", "")
    except (AttributeError, OSError):
        release = platform.release()
    return {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(),
            "system": platform.system(), "release": release}


# ------------------------------------------------------------------ one case --------
def run_one(kind, name, out, flightlogs=None, native=(), extra_args=(), frames_fed=None, sightings=None, cases=None):
    native_fc, native_est, native_ctl, native_det, native_log, native_cam, native_seq = (n in native for n, _ in NATIVE)
    import numpy as np
    import golden
    import harness

    cases = load_cases() if cases is None else cases     # a caller's own cases (tools/sim_racing/replay_rendered.py)
    np.random.seed(0)                     # FakeLink's sensor noise draws from the global RNG
    random.seed(0)
    # a fresh directory: the run numbering (run_dirs' counter beside runs/) is in the events
    import shutil
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    runs_dir = os.path.join(out, "runs")
    repl = {runs_dir: "<runs>", out: "<out>", REPO: "<repo>"}
    if kind == "replay":
        c = dict(cases["replay"][name])
        fl = flightlogs_dir(flightlogs)
        run_dir = os.path.join(fl, c["run"])
        repl[fl] = "<flightlogs>"
        inputs, frames = harness.read_inputs(os.path.join(run_dir, "flight.aigplog"))
        if not inputs:
            raise SystemExit(f"{run_dir}: no FC records in flight.aigplog")
        video_cls = harness.Video
        if native_cam:
            # the C++ image source decodes the recorded video (the same OpenCV calls; held to
            # harness.Video frame for frame by onboard/test_camera_native.py)
            from seqlib import native_cam as _nc
            video_cls = _nc.MkvSource
        if frames_fed:
            c["_frames_fed"] = []         # harness.ReplayGateSource._free appends (t_cap, camera frame)
        if sightings:
            c["_sightings"] = read_sightings(sightings)
        c.update(_inputs=inputs, _frames=frames,
                 _video=video_cls(os.path.join(run_dir, "camera.mkv"), video_first_frame(run_dir, c)))
        argv = list(c["args"])
        t0, t_end = inputs[0][0] - 0.01, inputs[-1][0] + 3.0
        skip = harness.INPUT_TOPICS + ("camera_frame",)
    else:
        f = cases["fake"][name]
        f = f if isinstance(f, dict) else {"args": f}       # a bare list is the arguments alone
        c = {"faults": f.get("faults")}
        argv = list(cases["fake_common"]) + list(f["args"]) + ["--fake"]
        # the virtual clock's end: a case whose session cannot end on its own names its own
        # `end_s`; every other ends itself long before the default
        t0 = 1000.0
        t_end = t0 + float(f.get("end_s", 600.0))
        skip = ()
    argv += ["--runs-dir", runs_dir]
    if native_fc:
        # a port stage switched on: held to the same baseline (the argv is in MANIFEST's case,
        # which the comparison does not read)
        argv += ["--native-fc", "on"]
    if native_est:
        argv += ["--native-est", "on"]
    if native_ctl:
        argv += ["--native-ctl", "on"]
    if native_det and kind == "replay":
        # the detector's C++ orchestration: the recorded replay's detector only (the fakes fly
        # without one, on --native eskf, which --native-det refuses)
        argv += ["--native-det", "on"]
    if native_log:
        argv += ["--native-log", "on"]
    if native_cam:
        argv += ["--native-cam", "on"]
    if native_seq:
        argv += ["--native-seq", "on"]
    argv += list(extra_args)          # --extra-args: an experiment's options, last (argparse: last wins)
    wall0 = time.time()
    code, ended, records, seq, clock, argv = fly(kind, argv, c, t0, t_end)
    flights = seq.flights if seq is not None else []
    # which FC link flew: a --native-fc run that fell back to the Python would match trivially
    from seqlib.link import NativePoller
    backend = ("C++" if isinstance(getattr(seq, "poller", None), NativePoller) else "Python") + " fc_link"
    if native_fc and (seq is None or not seq._fc_native or backend != "C++ fc_link"):
        raise SystemExit(f"--native-fc asked for, but the session flew the {backend}")
    est_cls = type(seq.est.e).__name__ if seq is not None and getattr(seq, "est", None) is not None else "no estimator"
    wrap_cls = type(seq.est).__name__ if seq is not None and getattr(seq, "est", None) is not None else ""
    backend += f", {wrap_cls}" if wrap_cls else ""
    if native_est and wrap_cls not in ("NativeEstimator", ""):
        raise SystemExit(f"--native-est asked for, but the session's estimator is {wrap_cls}")
    backend += f", {est_cls}"
    fus = type(seq.mapfuse).__name__ if seq is not None and getattr(seq, "mapfuse", None) is not None else "no map"
    backend += f", {fus}"
    if native_est and (est_cls != "FullNativeESKF15" or fus not in ("NativeMapFusion", "no map")):
        raise SystemExit(f"--native-est asked for, but the session flew {est_cls} and {fus}")
    law_cls = type(seq.law).__name__ if seq is not None and getattr(seq, "law", None) is not None else "no law"
    backend += f", {law_cls}"
    if native_ctl and law_cls not in ("NativeFlightLaw", "no law"):
        raise SystemExit(f"--native-ctl asked for, but the session flew {law_cls}")
    trk_cls = type(seq.tracker).__name__ if seq is not None and getattr(seq, "tracker", None) is not None else ""
    backend += f", {trk_cls}" if trk_cls else ""
    if native_ctl and trk_cls not in ("NativeGeometricTracker", ""):
        raise SystemExit(f"--native-ctl asked for, but the session flew {trk_cls}")
    hov_cls = type(seq.hover).__name__ if seq is not None and getattr(seq, "hover", None) is not None else ""
    backend += f", {hov_cls}" if hov_cls else ""
    if native_ctl and hov_cls not in ("NativeHoverController", ""):
        raise SystemExit(f"--native-ctl asked for, but the session flew {hov_cls}")
    log_cls = type(seq.log).__name__ if seq is not None and getattr(seq, "log", None) is not None else "no log"
    backend += f", {log_cls}"
    if native_log and log_cls != "NativeFlightLog":
        raise SystemExit(f"--native-log asked for, but the session flew {log_cls}")
    if native_cam and kind == "replay":
        backend += f", {type(c['_video']).__name__}"
    if native_seq:
        seq_cls = type(getattr(seq, "core", None)).__name__ if seq is not None else "no sequence"
        backend += f", {seq_cls}"
        if seq_cls != "SequencerCore":
            raise SystemExit(f"--native-seq asked for, but the session flew {seq_cls}")
    if frames_fed and kind == "replay":
        write_frames_fed(frames_fed, c["_frames_fed"])
    # the flight log's records, then each module's per-step inputs and outputs (harness `step`)
    m = golden.write(out, records + c.get("_steps", []), flights, golden.Normaliser(repl), skip_topics=skip,
                     case={"kind": kind, "name": name, "argv": argv, "env": environment()})
    print(f"[replay] {kind} {name} ({backend}): {ended}, exit {code}; {len(records)} records, "
          f"{len(m['files'])} files -> {out}; virtual {clock.t - t0:.1f} s in {time.time() - wall0:.0f} s wall, "
          f"{clock.n_tasks} tasks" + (f", {c['_video'].n_decoded} frames decoded" if kind == "replay" else ""),
          flush=True)
    return 0


def read_sightings(path):
    """--sightings FILE: a detector's output as tools/replay/v1pv2_frames.py's row schema (parquet):
    every row with `published` true, keyed by `camera_frame`, in `out_rank` order, as the
    map_fusion.Sighting fields -> {camera_frame: [dict, ...]}. NaN normal or range_sigma_m -> None. An optional `lat_s`
    column: the row's own delivery latency after the capture (the out-of-sequence acceptance test, --gate-map-oosm-s; harness.py
    ReplayGateSource._inject); null or absent, the detector's latency_ms."""
    import math
    import v1pv2_frames as V
    t = V._pyarrow().parquet.read_table(path)
    need = ("camera_frame", "published", "out_rank", "px", "py", "pz", "nx", "ny", "nz", "range_trusted",
            "range_sigma_m", "reproj_px", "area_px", "method", "opening_center")
    cov_cols = tuple(c for c in ("cov_xx", "cov_xy", "cov_xz", "cov_yy", "cov_yz", "cov_zz", "cov_normal_sigma")
                     if c in t.column_names)           # v1pv2_frames --pose-cov: the sweep's measured covariances
    miss = [k for k in need if k not in t.column_names]
    if miss:
        raise SystemExit(f"{path}: no column(s) {miss} (the v1pv2_frames row schema)")
    # a rank-k PARTIAL measurement (fused only with --gate-map-partial; eskf15.update_landmark_body_partial): part_k
    # (1..3; 0 or null: none), part_u0..8 the body-frame basis U column-major (3 x k used), part_r0..8 its k x k
    # covariance row-major, part_alias the 9t/9b alias flag
    part_cols = (("part_k", "part_alias") + tuple("part_u%d" % i for i in range(9)) + tuple("part_r%d" % i for i in range(9))
                 if "part_k" in t.column_names else ())
    part_cols += ("part_member",) if "part_member" in t.column_names else ()     # optional: the image-named stack member
    lat_cols = ("lat_s",) if "lat_s" in t.column_names else ()
    out = {}
    for r in t.select(list(need) + list(cov_cols) + list(part_cols) + list(lat_cols)).to_pylist():
        if not r["published"]:
            continue
        fin = lambda v: v is not None and v == v and not math.isinf(v)
        normal = [r["nx"], r["ny"], r["nz"]] if all(fin(v) for v in (r["nx"], r["ny"], r["nz"])) else None
        out.setdefault(int(r["camera_frame"]), []).append(dict(
            det=int(r["out_rank"]), pos=[r["px"], r["py"], r["pz"]], normal=normal,
            range_trusted=bool(r["range_trusted"]),
            range_sigma_m=r["range_sigma_m"] if fin(r["range_sigma_m"]) else None,
            reproj_px=r["reproj_px"] if r["reproj_px"] is not None else float("nan"),
            area_px=float(r["area_px"] or 0.0), method=str(r["method"]), opening_center=bool(r["opening_center"]),
            pos_cov=([[r["cov_xx"], r["cov_xy"], r["cov_xz"]], [r["cov_xy"], r["cov_yy"], r["cov_yz"]],
                      [r["cov_xz"], r["cov_yz"], r["cov_zz"]]] if cov_cols and fin(r["cov_xx"]) else None),
            cov_normal_sigma=(r["cov_normal_sigma"] if cov_cols and fin(r["cov_normal_sigma"]) else None)))
        if lat_cols and fin(r["lat_s"]):
            out[int(r["camera_frame"])][-1]["lat_s"] = float(r["lat_s"])
        k = int(r["part_k"] or 0) if part_cols else 0
        if k:
            out[int(r["camera_frame"])][-1]["partial"] = dict(
                U=[[r["part_u%d" % (3 * j + i)] for j in range(k)] for i in range(3)],
                R=[[r["part_r%d" % (k * i + j)] for j in range(k)] for i in range(k)], alias=bool(r["part_alias"]))
            if r.get("part_member"):
                out[int(r["camera_frame"])][-1]["partial"]["member"] = str(r["part_member"])
    for v in out.values():
        v.sort(key=lambda d: d["det"])
    print(f"[replay] --sightings {path}: {sum(len(v) for v in out.values())} published sightings on "
          f"{len(out)} camera frames, in the detector's place", flush=True)
    return out


def write_frames_fed(path, fed):
    """The frames the replay's gate source handed to the detector, in the order it did: one
    `t_cap,camera_frame` line each, t_cap as repr (the same text as mapgate's t_cap column)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("t_cap,camera_frame\n")
        for t_cap, frame_no in fed:
            fh.write(f"{float(t_cap)!r},{int(frame_no)}\n")
    print(f"[replay] {len(fed)} frames fed to the detector -> {path}", flush=True)


def fly(kind, argv, c, t0, t_end):
    """start_sequence.main(argv) on a virtual clock from t0, the board's threads as tasks:
    (exit code, how it ended, every published record, the StartSequence, the clock, argv)."""
    import harness
    import params
    import vclock
    clock = vclock.VirtualClock(t0)
    clock.end_t = t_end
    uninstall = vclock.install(clock)
    try:
        import start_sequence as ss
        from seqlib import runlog
        k = harness.make_classes(clock, ss, c)

        # what the board's threads did, as tasks (harness.py says why each is neutral)
        ss.RCTransmitter = k["VirtualTransmitter"]
        ss.KeyPoller = k["NoKeys"]
        _guard = ss.StartSequence._start_stall_guard
        ss.StartSequence._start_stall_guard = (
            lambda self: _guard(self) if self._fc_native else k["start_stall_guard"](self))
        # --native-fc on: the C++ FC link's classes on the clock (harness.native_classes)
        opt = [argv[i + 1] for i, x in enumerate(argv[:-1]) if x == "--native-fc"]
        if opt and opt[-1] == "on":
            nk = k["native_classes"]()
            ss.NativePoller = nk["ReplayNativePoller"] if kind == "replay" else nk["VirtualNativePoller"]
            ss.StartSequence._tx_class = lambda self: nk["VirtualNativeTransmitter"]
            if kind == "replay":
                ss.StartSequence._link_class = lambda self: k["ReplayLink"]
        if kind == "replay":
            ss.MSPLink = k["ReplayLink"]
            ss.Poller = k["ReplayPoller"]
            ss.CameraGateSource = k["ReplayGateSource"]
            if c.get("fake_link"):          # a --fake replay: the case's own FakeLink, built on the ReplayLink
                ss.FakeLink = c["fake_link"](k["ReplayLink"])

            def _start_camera(self):
                self.camera = k["ReplayCamera"](c["_frames"])
                self.camera_fps = 30.0
            ss.StartSequence._start_camera = _start_camera
        else:
            ss.Poller = k["VirtualPoller"]

        # every record the session publishes, the pre-arm ring and runless sessions included
        records = []

        def tap(cls):
            _publish = cls.publish

            def publish(self, topic, fields, values, timestamp_ns=None):
                ts = int(round(clock.t * 1e9)) if timestamp_ns is None else int(timestamp_ns)
                records.append((topic, tuple(fields), tuple(values), ts))
                return _publish(self, topic, fields, values, timestamp_ns=ts)
            cls.publish = publish
        tap(runlog.FlightLog)
        opt = [argv[i + 1] for i, x in enumerate(argv[:-1]) if x == "--native-log"]
        if opt and opt[-1] == "on":
            # --native-log on: the C++ log's face, tapped the same way; its queue never drops either
            from seqlib import native_log
            tap(native_log.NativeFlightLog)
            native_log.NativeFlightLog.QUEUE_RECORDS = 1 << 24

        # the topic writer's queue must never drop: the replay publishes far faster than a flight
        import topic_log
        _init = topic_log.AsyncTopicLogger.__init__

        def init(self, path, *a, **kw):
            kw["queue_records"] = 1 << 24
            _init(self, path, *a, **kw)
        topic_log.AsyncTopicLogger.__init__ = init

        # budgets off, over every layer the parse applies
        _parse = ss.parse_args

        def parse_args(argv_, ap=None):
            a = _parse(argv_, ap=ap)
            params.override(BUDGETS_OFF, "replay: the detector's wall-clock budgets off")
            return a
        ss.parse_args = parse_args

        # --max-session-s: main() arms a threading.Timer on the wall clock; this one runs on the
        # virtual clock. The option itself is left alone, so the resolved configuration (and
        # where each value came from) is the command line's own.
        class _Timer:
            def __init__(self, interval, fn, *a, **kw):
                self.interval, self.fn, self.cancelled = float(interval), fn, False

            def start(self):
                clock.at(clock.t + self.interval, lambda: None if self.cancelled else self.fn())

            def cancel(self):
                self.cancelled = True

        class _Threading:
            Timer = _Timer

            def __getattr__(self, name):
                return getattr(threading, name)
        ss.threading = _Threading()

        seqs = []
        _seq_init = ss.StartSequence.__init__

        def seq_init(self, a):
            _seq_init(self, a)
            seqs.append(self)
            k["install_faults"](self, c.get("faults"))
        ss.StartSequence.__init__ = seq_init

        # a `stall` fault: the control loop blocks here (it polls the gate source every tick)
        # while the clock runs every task on -- the poller, the RC stream, the stall guard
        _poll_gate = ss.StartSequence._poll_gate

        def poll_gate(self, now):
            stall = c.pop("_stall_s", None)
            if stall:
                clock.sleep(stall)
            return _poll_gate(self, now)
        ss.StartSequence._poll_gate = poll_gate

        ended = "the sequence returned"
        try:
            code = ss.main(argv)
        except vclock.ReplayEnd as e:
            code, ended = None, f"the inputs ran out ({e})"
        # --native-est queues the IMU: a session left by ReplayEnd never reached close_session's
        # drain, so the samples still queued are published here, before the records are taken
        for s_ in seqs:
            if getattr(s_, "est", None) is not None:
                with s_.est.lock:
                    pass
        return code, ended, records, (seqs[0] if seqs else None), clock, argv
    finally:
        uninstall()


def run_argv(argv, out=None):
    """Any `start_sequence.py --fake ...` command line on the virtual clock, its console and its
    exit code as the real one's: what onboard/test_start_sequence.py --virtual-clock runs, so the
    fake-flight test's own assertions judge the harness. With `out`, every record it published is
    written there as the baseline's canonical files (golden.py), so two flights of one command
    line can be compared as a check compares a case (onboard/test_seq_native.py)."""
    import numpy as np
    if "--fake" not in argv:
        raise SystemExit("run.py argv: only --fake command lines (a recorded run is `one replay CASE`)")
    cams = [argv[i + 1] for i, x in enumerate(argv[:-1]) if x == "--camera"]
    if cams and cams[-1] != "off":
        # GStreamer's camera (videotestsrc included) runs on the wall clock: a virtual second
        # passes in microseconds, PREFLIGHT counts no frames, and the session never gets ready
        raise SystemExit(f"run.py argv: --camera {cams[-1]} is a wall-clock pipeline; the virtual clock "
                         "runs --camera off (a recorded run's frames come through `one replay`)")
    np.random.seed(0)
    random.seed(0)
    # a runaway session ends (ReplayEnd after an hour of virtual time), never hangs
    if out is None:
        code = fly("fake", list(argv), {}, 1000.0, 1000.0 + 3600.0)[0]
        return 0 if code is None else code
    import golden
    import shutil
    out = os.path.abspath(out)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    runs_dir = os.path.join(out, "runs")
    c = {}
    argv = list(argv) + ["--runs-dir", runs_dir]
    code, ended, records, seq, clock, argv = fly("fake", argv, c, 1000.0, 1000.0 + 3600.0)
    flights = list(seq.flights) if seq is not None else []
    golden.write(out, records + c.get("_steps", []), flights,
                 golden.Normaliser({runs_dir: "<runs>", out: "<out>", REPO: "<repo>"}),
                 case={"kind": "argv", "argv": argv, "env": environment()})
    core = type(getattr(seq, "core", None)).__name__ if seq is not None else "no sequence"
    print(f"[replay] argv ({type(seq).__name__}, {core}): {ended}, exit {code}; {len(records)} records -> {out}", flush=True)
    return 0 if code is None else code


# ------------------------------------------------------------ baseline / check ------
def spawn(kind, name, out, flightlogs, native=(), extra_args="", frames_fed=None):
    """One case in a fresh interpreter (the flight modules read their parameters at import)."""
    # -s: no user site. The child inherits this environment as it is: no variable is set (the hash seed was, until
    # 2026-11-12; no flight output depends on the hash order -- each child draws its own seed and the cases still match the
    # baseline made with seed 0 -- so nothing fixes it)
    cmd = [sys.executable, "-s", os.path.abspath(__file__), "one", kind, name, "--out", out]
    if flightlogs:
        cmd += ["--flightlogs", flightlogs]
    cmd += [f"--native-{n}" for n in native]
    if extra_args:
        cmd += ["--extra-args", extra_args]
    if frames_fed and kind == "replay":
        cmd += ["--frames-fed", os.path.join(os.path.abspath(frames_fed), name + ".frames_fed.csv")]
    log = os.path.join(out + ".console.txt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(log, "w", encoding="utf-8") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    tail = open(log, encoding="utf-8", errors="replace").read().splitlines()[-1:] or [""]
    return r.returncode, tail[0], log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    p1 = sub.add_parser("one")
    p1.add_argument("kind", choices=("replay", "fake"))
    p1.add_argument("name")
    p1.add_argument("--out", required=True)
    p1.add_argument("--flightlogs")
    def native_options(p, what):
        for n, h in NATIVE:
            p.add_argument(f"--native-{n}", action="store_true", help=f"{what}{h} (start_sequence --native-{n} on)")
        p.add_argument("--native-all", action="store_true", help="every stage of the port switched on")

    def native_of(a):
        return tuple(n for n, _ in NATIVE if getattr(a, "native_all", False) or getattr(a, f"native_{n}", False))
    native_options(p1, "")
    p1.add_argument("--extra-args", default="", help="more start_sequence options, one string (an experiment)")
    p1.add_argument("--frames-fed", metavar="FILE",
                    help="replay cases: write every frame handed to the detector, in order (t_cap,camera_frame)")
    p1.add_argument("--sightings", metavar="PARQUET",
                    help="replay cases: the detector's output from this file (v1pv2_frames row schema, published "
                         "rows by camera frame) instead of running the detector (tools/learned/eval/scoreboard.py)")
    p2 = sub.add_parser("argv", help="any start_sequence --fake command line, after --, on the virtual clock")
    p2.add_argument("--out", help="write the flight's records here as canonical files (golden.py)")
    p2.add_argument("rest", nargs=argparse.REMAINDER)
    for nm in ("baseline", "check"):
        p = sub.add_parser(nm)
        p.add_argument("names", nargs="*")
        p.add_argument("--flightlogs")
        p.add_argument("--baseline", default=BASELINE)
        if nm == "check":
            p.add_argument("--keep", help="write the new run here instead of a temporary directory")
            # the baseline is still what flew: a stage switched on is held to the same files
            native_options(p, "fly with ")
            p.add_argument("--extra-args", default="",
                           help="more start_sequence options for every case, one string (an experiment, not a check)")
            p.add_argument("--frames-fed", metavar="DIR",
                           help="replay cases: write DIR/<case>.frames_fed.csv, every frame handed to the detector")
    a = ap.parse_args()
    cases = load_cases()
    if a.cmd == "list":
        for kind, n in all_cases(cases):
            print(f"{kind:7s} {n}")
        return 0
    if a.cmd == "argv":
        return run_argv(a.rest[1:] if a.rest[:1] == ["--"] else a.rest, out=a.out)
    if a.cmd == "one":
        import shlex
        return run_one(a.kind, a.name, os.path.abspath(a.out), a.flightlogs, native=native_of(a),
                       extra_args=shlex.split(a.extra_args), frames_fed=a.frames_fed, sightings=a.sightings)

    names = a.names or [n for _, n in all_cases(cases)]
    fails = 0
    tmp = None if a.cmd == "baseline" or getattr(a, "keep", None) else tempfile.mkdtemp(prefix="replay_check_")
    root = a.baseline if a.cmd == "baseline" else (a.keep or tmp)
    for n in names:
        kind = find(cases, n)
        out = os.path.join(root, n)
        t0 = time.time()
        rc, tail, log = spawn(kind, n, out, a.flightlogs, native=native_of(a),
                              extra_args=getattr(a, "extra_args", ""), frames_fed=getattr(a, "frames_fed", None))
        if rc != 0:
            fails += 1
            print(f"FAIL {n}: exit {rc} ({log}): {tail}")
            continue
        if a.cmd == "baseline":
            print(f"wrote {n} ({time.time() - t0:.0f} s): {tail}")
            continue
        import golden
        if not os.path.isfile(os.path.join(a.baseline, n, "MANIFEST.json")):
            # a case added to cases.yaml without its baseline: a failure, named, and the other cases still run
            fails += 1
            print(f"NO BASELINE {n}: `run.py baseline {n}` writes {os.path.join(a.baseline, n)}")
            continue
        diffs = golden.compare(os.path.join(a.baseline, n), out)
        if diffs:
            fails += 1
            print(f"DIFF {n}:")
            for f, what in diffs:
                print(f"    {f}: {what}")
        else:
            print(f"SAME {n} ({time.time() - t0:.0f} s)")
    if tmp and not fails:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
