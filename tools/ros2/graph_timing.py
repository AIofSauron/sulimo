#!/usr/bin/env python3
"""Timing of the ROS 2 graph from one run: every hop the run's own records can time, and (with the rosbag2 sink) every topic's
delivery to the logger.

    python3 -s tools/ros2/graph_timing.py analyze RUN_DIR [--launch-log FILE] [--stats-dir DIR] [--tegrastats FILE] --out timing.json
    python3 -s tools/ros2/graph_timing.py compare A.json B.json ... [--labels a,b,...]

`analyze` reads, from RUN_DIR (a run directory the logger wrote):
  flight.aigplog   -- the hops the records carry, on the session clock (CLOCK_MONOTONIC; native/logging/topics.hpp):
                      camera_frame (capture -> handoff, frame gaps), mapgate (capture -> fused, det_ms, offer_ms), fc_imu (the IMU's
                      arrival period, the MSP round trip t - t_sent), est (the estimate's period), cmd (the control tick's period)
  bag/             -- with sink:=rosbag2: each message's receive time at the logger (the bag's timestamp: the logger's session clock,
                      logger_node.cpp) against its header stamp (the publisher's, same clock), per topic; the tick's turnaround
                      (/seq/status and /cmd/sticks carry the same tick stamp); the /est/state age at each tick; the loop counters'
                      lag (/guidance/status, /est/fusion against /seq/status); the RC frames sent a second (/fc/link frames_sent).
                      Reading the bag needs ROS 2 sourced (rosbag2_py).
The tick's overruns are counted against 25 and 40 ms (50 Hz's) and against the bundle's own seq.loop_hz (1.25 and 2 ticks).
and, when given: the launch log's exit summaries (estimator, detector, GSC), the nodes' det_stats/ml_stats/gsc_stats JSON files
(launch arguments of the same names), a tegrastats log (CPU and GPU load).

A bench replay (the bundle's launch_args.bench_replay set: drone.launch.py bench_replay:=) is cut at the recording's last fc_imu
record: after it the link is silent, the estimate goes stale and the sequencer lands, which is the end of the recording, not a stall
of the graph (`window` in the output says where it was cut and how many records were dropped). In a replay the fc_* records are the
RECORDING's (log_replay_node plays them at their recorded times), so their periods and MSP round trips time the recorded drone's
link, not this board's; the camera's frames are the recording's too (no capture -> handoff); what the replay measures is the graph
from the frame's handoff on: the detector, the sightings' delivery, the fusion, the estimate, guidance and the control tick.

On the live camera (image_source's gst source, native/camera/gst_camera.cpp) a frame's stamp is the pipeline's base time plus the
buffer's PTS, and its capture -> handoff is the appsink callback's time less that stamp. On Gimli's Argus pipeline (2026-12-08) that
is ~0.03 ms: the stamp is effectively the handoff, not the sensor's exposure, so the exposure -> handoff delay is in no record here.
The configured cam_dt (--cam-dt-ms; t_cap = stamp + cam_dt) is what stands in for it, and this tool cannot check it.

The logger is one single-threaded process, so a receive time there is an upper bound on what any other subscriber saw: its own
queueing is in it. Every latency here is a measurement of this run; nothing is modelled.
"""
import argparse
import bisect
import glob
import json
import math
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "onboard"))


def stats(xs, scale=1.0):
    """n, p50/p95/p99, max, mean of xs (times scale); None when empty"""
    xs = sorted(x * scale for x in xs if x is not None and math.isfinite(x))
    if not xs:
        return None
    q = lambda p: xs[min(len(xs) - 1, int(p / 100.0 * len(xs)))]   # noqa: E731 -- the preflight's own percentile (index int(p*n))
    return dict(n=len(xs), p50=round(q(50), 3), p95=round(q(95), 3), p99=round(q(99), 3), max=round(xs[-1], 3),
                mean=round(sum(xs) / len(xs), 3))


def periods(ts):
    ts = sorted(ts)
    return [b - a for a, b in zip(ts, ts[1:])]


def rate_hz(ts):
    return round((len(ts) - 1) / (max(ts) - min(ts)), 3) if len(ts) > 1 and max(ts) > min(ts) else None


def over(xs, limit):
    return sum(1 for x in xs if x > limit)


# ---------------------------------------------------------------- flight.aigplog
def read_log(path):
    from topic_log import iter_records
    recs = {}
    for r in iter_records(path, on_truncated="stop"):
        if r["type"] == "data":
            d = dict(zip(r["fields"], r["values"]))
            d["_t"] = r["timestamp_ns"] * 1e-9
            recs.setdefault(r["topic"], []).append(d)
    return recs


def phase_windows(recs):
    """[(phase, t0, t1)] from the cmd records' phase field"""
    out = []
    for c in recs.get("cmd", []):
        if not out or out[-1][0] != c["phase"]:
            out.append([c["phase"], c["_t"], c["_t"]])
        else:
            out[-1][2] = c["_t"]
    return [tuple(w) for w in out]


def frame_chain(first, cf, cam_dt_s):
    """Each fused primary row (not GSC's) split along its frame: the frame's stamp -> its handoff (camera_frame t_handoff_s: the
    image source handing the frame out), the detector's own time (det_ms: its callback's start to the sightings built,
    gate_detector_node on_image), and what is left of handoff -> fused (the image's delivery and the wait for the detector, the
    sightings' publish and delivery, the estimator's queue, the offer). A row is joined to its frame by the stamp: t_cap - cam_dt
    is the frame's stamp (gate_detector_node: t_cap = stamp + cam_dt_s), matched within 1 ms. None without handoff times."""
    frames = sorted((c["_t"], c["t_handoff_s"]) for c in cf if c.get("t_handoff_s"))
    if not frames:
        return None
    fs = [a for a, _ in frames]
    rows = []
    for r in first:
        if r["t_cap"] <= 0 or "gsc" in str(r["method"]):
            continue
        st = r["t_cap"] - cam_dt_s
        i = bisect.bisect_left(fs, st - 1e-3)
        if i < len(fs) and abs(fs[i] - st) <= 1e-3:
            h = frames[i][1]
            rows.append(((h - st) * 1e3, r["det_ms"], (r["_t"] - h) * 1e3))
    if not rows:
        return None
    return dict(n=len(rows), primary_first_rows=sum(1 for r in first if "gsc" not in str(r["method"])),
                stamp_to_handoff_ms=stats([a for a, _, _ in rows]), det_ms=stats([b for _, b, _ in rows]),
                handoff_to_fused_ms=stats([c for _, _, c in rows]),
                handoff_to_fused_less_det_ms=stats([c - b for _, b, c in rows]),
                stamp_to_fused_ms=stats([a + c for a, _, c in rows]))


def log_hops(recs, cam_dt_s, loop_hz=None):
    o = {}
    cf = recs.get("camera_frame", [])
    if cf:
        fr = [c["frame"] for c in cf]
        gaps = [b - a - 1 for a, b in zip(fr, fr[1:]) if b - a > 1]
        o["camera_frame"] = dict(n=len(cf), rate_hz=rate_hz([c["_t"] for c in cf]),
                                 capture_to_handoff_ms=stats([c["latency_ms"] for c in cf if c["latency_ms"] > 0]),
                                 stamp_to_handoff_ms=stats([(c["t_handoff_s"] - c["_t"]) * 1e3 for c in cf if c.get("t_handoff_s")]),
                                 frame_interval_ms=stats([c["dt_ms"] for c in cf if c["dt_ms"] > 0]),
                                 frames_missing=sum(gaps), gap_events=len(gaps))
    mg = recs.get("mapgate", [])
    if mg:
        def split(rows):
            lat = [(r["_t"] - r["t_cap"]) for r in rows if r["t_cap"] > 0]
            return dict(capture_to_fused_ms=stats(lat, 1e3),
                        capture_to_fused_from_stamp_ms=stats([x + cam_dt_s for x in lat], 1e3),   # t_cap = stamp + cam_dt
                        over_120ms=over([x * 1e3 for x in lat], 120.0), over_150ms=over([x * 1e3 for x in lat], 150.0),
                        det_ms=stats([r["det_ms"] for r in rows if r["det_ms"] > 0]),
                        offer_ms=stats([r["offer_ms"] for r in rows if r["offer_ms"] > 0]))
        first = [r for r in mg if not str(r["status"]).startswith("redo")]
        methods = sorted({str(r["method"]) for r in mg})
        o["mapgate"] = dict(rows=len(mg), redo_rows=len(mg) - len(first), accepted=sum(1 for r in first if r["accepted"]),
                            methods={m: sum(1 for r in first if str(r["method"]) == m) for m in methods},
                            statuses={s: sum(1 for r in first if str(r["status"]) == s) for s in sorted({str(r["status"]) for r in first})},
                            all=split(first), accepted_rows=split([r for r in first if r["accepted"]]),
                            by_method={m: split([r for r in first if str(r["method"]) == m]) for m in methods})
        chain = frame_chain(first, cf, cam_dt_s)
        if chain:
            o["mapgate"]["chain"] = chain
    imu = recs.get("fc_imu", [])
    if imu:
        ts = [r["_t"] for r in imu]
        per = [x * 1e3 for x in periods(ts)]
        rtt = [(r["_t"] - r["t_sent"]) * 1e3 for r in imu if r["t_sent"] > 0]
        o["fc_imu"] = dict(n=len(imu), rate_hz=rate_hz(ts), period_ms=stats(per), over_10ms=over(per, 10.0), over_20ms=over(per, 20.0),
                           msp_round_trip_ms=stats(rtt))
    est = recs.get("est", [])
    cmd = recs.get("cmd", [])
    if est:                                                 # the core's decimated log record, stamped at its IMU sample's time
        # (estimator_node on_imu): its spacing is the decimation, not a latency. Before the control loop starts (PREFLIGHT) the core
        # writes no record for ~2 s at a time while /est/state keeps going out, so the spacing is taken from the first control tick on.
        t_loop = min(r["_t"] for r in cmd) if cmd else None
        ts_all = [r["_t"] for r in est]
        ts = [t for t in ts_all if t_loop is None or t >= t_loop]
        per, per_all = [x * 1e3 for x in periods(ts)], [x * 1e3 for x in periods(ts_all)]
        o["est"] = dict(n=len(ts), rate_hz=rate_hz(ts), from_t=t_loop, period_ms=stats(per), over_10ms=over(per, 10.0),
                        over_20ms=over(per, 20.0), n_all=len(ts_all), period_ms_all=stats(per_all),
                        note="the estimator's decimated log record, from the first control tick on (period_ms_all: the whole log, "
                             "PREFLIGHT's pauses in it); /est/state goes out on every IMU sample")
    if cmd:
        per = [x * 1e3 for x in periods([r["_t"] for r in cmd])]
        o["cmd_tick"] = dict(n=len(cmd), rate_hz=rate_hz([r["_t"] for r in cmd]), period_ms=stats(per), over_25ms=over(per, 25.0),
                             over_40ms=over(per, 40.0), phases=[(p, round(a, 3), round(b, 3)) for p, a, b in phase_windows(recs)])
        if loop_hz:                                         # the overruns against the run's own tick (25 / 40 ms above are 50 Hz's)
            tick_ms = 1e3 / loop_hz
            o["cmd_tick"].update(nominal_ms=round(tick_ms, 3), over_1_25_ticks=over(per, 1.25 * tick_ms),
                                 over_2_ticks=over(per, 2.0 * tick_ms))
    asc = recs.get("assoc", [])
    if asc:
        o["assoc"] = dict(n=len(asc), det_ms=stats([r["det_ms"] for r in asc if r["det_ms"] > 0]),
                          det_frames_per_record=stats([r["det_frames"] for r in asc]))
    o["record_counts"] = {k: len(v) for k, v in sorted(recs.items())}
    return o


# ---------------------------------------------------------------- the bag
def stamp_s(msg):
    h = getattr(msg, "header", None)
    if h is None:
        return None
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def read_bag(bagdir):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    meta = open(os.path.join(bagdir, "metadata.yaml"), encoding="utf-8").read()
    sid = re.search(r"storage_identifier:\s*(\S+)", meta)
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bagdir, storage_id=sid.group(1) if sid else "sqlite3"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    cls = {}
    out = {}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        if topic not in cls:
            try:
                cls[topic] = get_message(types[topic])
            except (AttributeError, ModuleNotFoundError, ValueError):
                cls[topic] = None
        rec = dict(rx=t_ns * 1e-9)
        if cls[topic] is not None:
            m = deserialize_message(data, cls[topic])
            rec["hs"] = stamp_s(m)
            for f in ("loop_n", "phase", "frames_sent"):
                if hasattr(m, f):
                    rec[f] = getattr(m, f)
        out.setdefault(topic, []).append(rec)
    return types, out


def bag_hops(types, msgs):
    o = {"topics": {}}
    for topic, rs in sorted(msgs.items()):
        rx = [r["rx"] for r in rs]
        per = [x * 1e3 for x in periods(rx)]
        lat = [(r["rx"] - r["hs"]) * 1e3 for r in rs if r.get("hs")]
        o["topics"][topic] = dict(type=types.get(topic), n=len(rs), rate_hz=rate_hz(rx), rx_interval_ms=stats(per),
                                  max_gap_ms=round(max(per), 3) if per else None, header_to_logger_ms=stats(lat))
    st = {round(r["hs"], 6): r["rx"] for r in msgs.get("/seq/status", []) if r.get("hs")}
    sk = {round(r["hs"], 6): r["rx"] for r in msgs.get("/cmd/sticks", []) if r.get("hs")}
    both = sorted(set(st) & set(sk))
    if both:
        o["tick"] = dict(ticks_with_status_and_sticks=len(both), status_ticks=len(st), sticks_ticks=len(sk),
                         tick_to_status_at_logger_ms=stats([st[k] - k for k in both], 1e3),
                         tick_to_sticks_at_logger_ms=stats([sk[k] - k for k in both], 1e3),
                         status_to_sticks_at_logger_ms=stats([sk[k] - st[k] for k in both], 1e3))
    es = sorted((r["rx"], r["hs"]) for r in msgs.get("/est/state", []) if r.get("hs"))
    if es and st:
        erx = [a for a, _ in es]
        age = []
        for tick, rx in st.items():
            i = bisect.bisect_right(erx, rx) - 1          # the newest state the logger held when the tick's status arrived
            if i >= 0:
                age.append(tick - es[i][1])
        o["est_state_age_at_tick_ms"] = stats(age, 1e3)
    seqn = sorted((r["rx"], r["loop_n"]) for r in msgs.get("/seq/status", []) if "loop_n" in r)
    if seqn:
        srx = [a for a, _ in seqn]
        for topic in ("/guidance/status", "/est/fusion"):
            lag = []
            for r in msgs.get(topic, []):
                if "loop_n" in r:
                    i = bisect.bisect_right(srx, r["rx"]) - 1
                    if i >= 0:
                        lag.append(seqn[i][1] - r["loop_n"])
            if lag:
                o.setdefault("loop_lag_ticks", {})[topic] = stats(lag)
        ns = [n for _, n in seqn]
        o["seq_status_loop_gaps"] = sum(1 for a, b in zip(ns, ns[1:]) if b - a > 1)
    # the RC stream: /fc/link's frames_sent (the transmitter's count, fc_link_core note_sent) against its header stamp, from its
    # first frame on. In a bench replay it is log_replay_node's own transmitter, which writes to no port.
    lk = sorted((r["hs"], r["frames_sent"]) for r in msgs.get("/fc/link", []) if r.get("hs") and r.get("frames_sent", 0) > 0)
    if len(lk) > 1 and lk[-1][0] > lk[0][0]:
        per = [(f1 - f0) / (t1 - t0) for (t0, f0), (t1, f1) in zip(lk, lk[1:]) if t1 > t0]
        o["rc_frames"] = dict(frames=lk[-1][1] - lk[0][1], seconds=round(lk[-1][0] - lk[0][0], 3),
                              rate_hz=round((lk[-1][1] - lk[0][1]) / (lk[-1][0] - lk[0][0]), 3), per_link_msg_hz=stats(per))
    return o


# ---------------------------------------------------------------- the rest
SUMMARY = re.compile(r"(capture -> fused|capture -> rows|frames never seen|det_stats|gsc_stats|frames cut|over budget|"
                     r"camera frames|p50|p99|dropped|stall|late)", re.I)


def launch_summaries(path):
    if not path or not os.path.isfile(path):
        return None
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    clean = [re.sub(r"\x1b\[[0-9;]*m", "", l) for l in lines]
    return dict(summary_lines=[l for l in clean if SUMMARY.search(l)][-80:],
                errors=[l for l in clean if re.search(r"\[(ERROR|FATAL)\]|process has died", l)][-40:],
                warnings=len([l for l in clean if "[WARN]" in l]))


def tegra(path):
    if not path or not os.path.isfile(path):
        return None
    cpu, gpu, emc = [], [], []
    for l in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"CPU \[([^\]]*)\]", l)
        if m:
            v = [int(x) for x in re.findall(r"(\d+)%@", m.group(1))]
            if v:
                cpu.append(sum(v) / len(v))
        m = re.search(r"GR3D_FREQ (\d+)%", l)
        if m:
            gpu.append(int(m.group(1)))
        m = re.search(r"EMC_FREQ (\d+)%", l)
        if m:
            emc.append(int(m.group(1)))
    return dict(samples=len(cpu), cpu_mean_pct=stats(cpu), gpu_pct=stats(gpu), emc_pct=stats(emc))


def analyze(a):
    run = os.path.abspath(a.run_dir)
    log = os.path.join(run, "flight.aigplog")
    try:
        bundle = json.load(open(os.path.join(run, "bundle.json"), encoding="utf-8"))
    except (OSError, ValueError):
        bundle = {}
    cam_dt_s = 0.0                                          # bundle.py: est.cam_dt_s and vision.cam_dt_s, both from --cam-dt-ms
    for sec in ("est", "vision"):
        v = (bundle.get(sec) or {}).get("cam_dt_s") if isinstance(bundle.get(sec), dict) else None
        if v is not None:
            cam_dt_s = float(v)
            break
    replay = bool(((bundle.get("launch_args") or {}).get("bench_replay") or "").strip())
    recs = read_log(log) if os.path.isfile(log) else None
    t_end = None
    if recs is not None and replay and recs.get("fc_imu"):
        t_end = max(r["_t"] for r in recs["fc_imu"])        # the recording's last IMU record: the replay's end
        n0 = sum(len(v) for v in recs.values())
        recs = {k: [r for r in v if r["_t"] <= t_end] for k, v in recs.items()}
        cut = n0 - sum(len(v) for v in recs.values())
    seq, fc = bundle.get("seq"), bundle.get("fc")          # bundle.py: seq.loop_hz (the tick), fc.rc_hz (the RC stream)
    loop_hz = float(seq["loop_hz"]) if isinstance(seq, dict) and seq.get("loop_hz") else None
    rc_hz = float(fc["rc_hz"]) if isinstance(fc, dict) and fc.get("rc_hz") else None
    out = dict(run_dir=run, cam_dt_s=cam_dt_s, config=dict(loop_hz=loop_hz, rc_hz=rc_hz),
               log=log_hops(recs, cam_dt_s, loop_hz) if recs is not None else None,
               window=dict(bench_replay=replay, t_end=t_end, log_records_cut=cut if t_end is not None else 0,
                           fc_records_are=("the recording's (log_replay_node)" if replay else "this board's FC link")))
    bags = sorted(glob.glob(os.path.join(run, "**", "metadata.yaml"), recursive=True))
    if bags:
        types, msgs = read_bag(os.path.dirname(bags[0]))
        if t_end is not None:
            msgs = {k: [r for r in v if r["rx"] <= t_end] for k, v in msgs.items()}
        out["bag"] = bag_hops(types, msgs)
        out["bag"]["dir"] = os.path.dirname(bags[0])
        out["bag"]["bytes"] = sum(os.path.getsize(f) for f in glob.glob(os.path.join(os.path.dirname(bags[0]), "*")))
    out["launch"] = launch_summaries(a.launch_log)
    if a.stats_dir:
        for k in ("det_stats", "ml_stats", "gsc_stats"):
            p = os.path.join(a.stats_dir, k + ".json")
            if os.path.isfile(p):
                try:
                    out[k] = json.load(open(p, encoding="utf-8"))
                except ValueError:
                    out[k] = open(p, encoding="utf-8", errors="replace").read()[-4000:]
    out["tegrastats"] = tegra(a.tegrastats)
    out["log_bytes"] = os.path.getsize(log) if os.path.isfile(log) else None
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(f"wrote {a.out}")


ROWS = [("loop_hz (the bundle)", ("config", "loop_hz")),
        ("rc_hz (the bundle)", ("config", "rc_hz")),
        ("capture->handoff p50 / p99 ms (live: from the PTS)", ("log", "camera_frame", "capture_to_handoff_ms")),
        ("camera frames missing", ("log", "camera_frame", "frames_missing")),
        ("capture->fused, all first rows p50 / p99 ms", ("log", "mapgate", "all", "capture_to_fused_ms")),
        ("capture->fused, accepted p50 / p99 ms", ("log", "mapgate", "accepted_rows", "capture_to_fused_ms")),
        ("  rows over 120 ms (preflight bar)", ("log", "mapgate", "accepted_rows", "over_120ms")),
        ("  frame stamp->handoff p50 / p99 ms", ("log", "mapgate", "chain", "stamp_to_handoff_ms")),
        ("  handoff->fused p50 / p99 ms", ("log", "mapgate", "chain", "handoff_to_fused_ms")),
        ("  handoff->fused less det_ms p50 / p99 ms", ("log", "mapgate", "chain", "handoff_to_fused_less_det_ms")),
        ("det_ms p50 / p99 (fused rows)", ("log", "mapgate", "all", "det_ms")),
        ("det_ms p50 / p99 (assoc records, every frame)", ("log", "assoc", "det_ms")),
        ("main net frame p50 / p99 / max ms (ml_stats)", ("ml_stats", "deadline")),
        ("  frames cut at the deadline", ("ml_stats", "deadline", "cut")),
        ("  frames over the deadline", ("ml_stats", "deadline", "overrun")),
        ("  camera frames never seen", ("ml_stats", "deadline", "camera_frames_not_seen")),
        ("GSC chain p50 / p99 / max ms", ("gsc_stats", "deadline", "chain")),
        ("  GSC chain frames cut", ("gsc_stats", "deadline", "chain", "cut")),
        ("  GSC rows published", ("gsc_stats", "n_rows")),
        ("fusion offer_ms p50 / p99", ("log", "mapgate", "all", "offer_ms")),
        ("IMU period p50 / p99 ms", ("log", "fc_imu", "period_ms")),
        ("  IMU gaps over 20 ms", ("log", "fc_imu", "over_20ms")),
        ("MSP round trip p50 / p99 ms", ("log", "fc_imu", "msp_round_trip_ms")),
        ("est log record spacing p50 / p99 ms (from the 1st tick)", ("log", "est", "period_ms")),
        ("control tick p50 / p99 / max ms", ("log", "cmd_tick", "period_ms")),
        ("  ticks over 25 ms", ("log", "cmd_tick", "over_25ms")),
        ("  ticks over 1.25 ticks", ("log", "cmd_tick", "over_1_25_ticks")),
        ("  ticks over 2 ticks", ("log", "cmd_tick", "over_2_ticks")),
        ("bag: RC frames sent /s", ("bag", "rc_frames", "rate_hz")),
        ("bag: tick->sticks at logger p50 / p99 ms", ("bag", "tick", "tick_to_sticks_at_logger_ms")),
        ("bag: /est/state age at tick p50 / p99 ms", ("bag", "est_state_age_at_tick_ms")),
        ("CPU mean % (tegrastats) p50 / p99", ("tegrastats", "cpu_mean_pct")),
        ("GPU % (tegrastats) p50 / p99", ("tegrastats", "gpu_pct"))]


def dig(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def fmt(v, max_too=False):
    if v is None:
        return "-"
    if isinstance(v, dict) and "p50" in v:
        return f"{v['p50']:.1f} / {v['p99']:.1f}" + (f" / {v['max']:.1f}" if max_too else "")
    return str(v)


def compare(a):
    runs = [json.load(open(p, encoding="utf-8")) for p in a.files]
    labels = a.labels.split(",") if a.labels else [os.path.basename(os.path.dirname(os.path.abspath(p))) for p in a.files]
    w = max(len(n) for n, _ in ROWS) + 2
    print("".ljust(w) + "".join(l[:22].ljust(24) for l in labels))
    for name, path in ROWS:
        print(name.ljust(w) + "".join(fmt(dig(r, path), "max" in name).ljust(24) for r in runs))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    an = sp.add_parser("analyze")
    an.add_argument("run_dir")
    an.add_argument("--launch-log")
    an.add_argument("--stats-dir")
    an.add_argument("--tegrastats")
    an.add_argument("--out", required=True)
    cp = sp.add_parser("compare")
    cp.add_argument("files", nargs="+")
    cp.add_argument("--labels")
    a = p.parse_args()
    analyze(a) if a.cmd == "analyze" else compare(a)


if __name__ == "__main__":
    main()
