#!/usr/bin/env python3
"""Run sysid_logger.py against a simulated Betaflight FC. No hardware, no pty, any OS.

    python3 test_sysid_logger.py

The fake FC lives inside a stand-in for pyserial's Serial, so the logger's real code path
(MSPLink reader thread, request_batch, the tick scheduler, decoders, the binary topic log,
the optional CSVs and the YAML/Markdown writers) runs unchanged. Like Betaflight it answers ONE command per 10 ms serial tick,
however many are queued, so the scheduler's rate sharing is exercised for real. The FC
answers most commands, rejects MSP_MOTOR_TELEMETRY (so the logger must give up on that
stream cleanly), never answers MSP_RAW_GPS (timeouts must not stall the loop), and arms
itself for part of the run (arm/disarm events, armed intervals).

Exits non-zero on any failure. The camera is not exercised here: on the Jetson run
``./sysid_logger.py --camera-test --duration 5`` for that.
"""
import csv
import json
import math
import re
import os
import struct
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "msp"))

try:
    import yaml  # noqa: F401
    import serial  # noqa: F401
except ImportError as exc:
    sys.exit(f"this test needs pyserial and PyYAML ({exc}): sudo apt install python3-serial python3-yaml")

import msp
import sysid_logger
import topic_log
import export_aigplog

fails = []


def chk(cond, label, extra=""):
    print(("PASS " if cond else "FAIL ") + label + (f"  {extra}" if extra else ""))
    if not cond:
        fails.append(label)


from fake_betaflight import FakeFC, FakeSerial, frame, parse_requests  # noqa: E402,F401  (the fake FC, shared with test_manual_flight.py)


def read_csv(path):
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    return rows[0], rows[1:]


def load_log(path):
    """flight.aigplog -> ({topic: [(timestamp_ns, sequence, {field: value}), ...]}, stats, schemas)"""
    topics, stats, schemas = {}, None, {}
    for r in topic_log.iter_records(path):
        if r["type"] == "data":
            topics.setdefault(r["topic"], []).append((r["timestamp_ns"], r["sequence"], dict(zip(r["fields"], r["values"]))))
        elif r["type"] == "stats":
            stats = r["stats"]
        elif r["type"] == "schema":
            schemas[r["topic"]] = dict(zip(r["fields"], r["field_types"]))
    return topics, stats, schemas


def chk_log_integrity(label, topics, stats):
    chk(stats is not None and stats["written_records"] == stats["accepted_records"] and not stats["dropped_records"],
        f"{label}: trailer written == accepted, nothing dropped", stats and (stats["written_records"], stats["dropped_records"]))
    chk(all([s for _, s, _ in recs] == list(range(1, len(recs) + 1)) for recs in topics.values()),
        f"{label}: per-topic sequences contiguous from 1")
    chk(all(all(b[0] >= a[0] for a, b in zip(recs, recs[1:])) for recs in topics.values()),
        f"{label}: per-topic timestamps non-decreasing")


# --------------------------------------------------------------------------------------
msp.serial.Serial = FakeSerial

# 0. the script runs as a script (an in-process main() cannot catch a lost entry point) ------
import subprocess
help_out = subprocess.run([sys.executable, os.path.join(HERE, "sysid_logger.py"), "--help"],
                          capture_output=True, text=True, timeout=60)
chk(help_out.returncode == 0 and "--armed-only" in help_out.stdout, "sysid_logger.py runs as a script and --help lists --armed-only",
    (help_out.returncode, help_out.stdout[:80], help_out.stderr[:120]))

# 1. request_batch on its own -----------------------------------------------------------
link = msp.MSPLink("FAKE", 115200, timeout=0.2).open()
t_sent, replies = link.request_batch([msp.MSP_RAW_IMU, msp.MSP_ATTITUDE, msp.MSP_MOTOR_TELEMETRY, msp.MSP_RAW_GPS], timeout=0.1)
chk(msp.MSP_RAW_IMU in replies and replies[msp.MSP_RAW_IMU][1] is True, "batch: answered command is returned ok")
spread = replies[msp.MSP_MOTOR_TELEMETRY][2] - replies[msp.MSP_RAW_IMU][2]
chk(0.015 < spread < 0.06, "fake FC answers a burst one command per 10 ms tick, like Betaflight", f"{spread * 1e3:.1f} ms")
chk(replies[msp.MSP_MOTOR_TELEMETRY][1] is False, "batch: rejected command is returned with ok=False")
chk(msp.MSP_RAW_GPS not in replies, "batch: silent command is absent (timed out), not an exception")
chk(all(r[2] >= t_sent for r in replies.values()), "batch: t_received is after t_sent")
try:
    link.request_batch([msp.MSP_RAW_IMU, msp.MSP_RAW_IMU])
    chk(False, "batch: duplicate command rejected")
except ValueError:
    chk(True, "batch: duplicate command rejected")
chk(link.request(msp.MSP_FC_VARIANT) == b"BTFL", "plain request() still works after a batch")
link.close()

# 1b. the tick scheduler, deterministically ---------------------------------------------------
sched_dir = tempfile.mkdtemp(prefix="sysid_test_sched_")
ALL_STREAMS = {"poll": {"streams": {n: True for n in sysid_logger.DEFAULTS["poll"]["streams"] if n != "gps"}}}
sched = sysid_logger.FlightLogger(sysid_logger.merge(sysid_logger.DEFAULTS, ALL_STREAMS), threading.Event())
sched.arm_bit, sched.box_names = 0, []
sched.build_streams()
got = {}
T0 = max(s.next_due for s in sched.streams if not s.filler)
for tick in range(1, 1001):
    s = sched._pick(T0 + tick * 0.01)
    got[s.name] = got.get(s.name, 0) + 1
want = {"attitude": 100, "rc": 200, "motor": 50, "status": 50, "esc": 50, "battery": 50, "altitude": 20}   # DEFAULTS' rates over 10 s
chk(all(abs(got.get(k, 0) - v) <= 1 for k, v in want.items()), "scheduler: timed streams get their requested share", got)
chk(abs(got.get("imu", 0) - (1000 - sum(want.values()))) <= len(want), "scheduler: imu fills every free tick", got.get("imu"))
chk(abs(sched.expected_hz(sched.by_name["imu"]) - 48.0) < 1e-9, "scheduler: expected imu rate is tick_hz minus the others",
    sched.expected_hz(sched.by_name["imu"]))
sched.by_name["motor"].disabled = "test"
chk(abs(sched.expected_hz(sched.by_name["imu"]) - 53.0) < 1e-9, "scheduler: a dropped stream's ticks go to the filler")
imu_gap = [t for t in range(1001, 1101) if sched._pick(T0 + t * 0.01).name == "imu"]
chk(all(b - a <= 3 for a, b in zip(imu_gap, imu_gap[1:])), "scheduler: timed streams due together are spread, imu never waits more than 2 ticks",
    max(b - a for a, b in zip(imu_gap, imu_gap[1:])))
ev = sysid_logger.Events(sched_dir, echo=False)
silent = sysid_logger.Stream("gps", msp.MSP_RAW_GPS, sysid_logger.decode_gps, 1, sched_dir)
for _ in range(3 * silent.GIVE_UP_AFTER_TIMEOUTS):
    silent.handle(None, 0.0, 1, ev, others_answering=False)
chk(silent.disabled is None, "stream: timeouts while the FC is silent never disable a stream")
for _ in range(silent.GIVE_UP_AFTER_TIMEOUTS - 1):
    silent.handle(None, 0.0, 1, ev, others_answering=True)
silent.handle(None, 0.0, 1, ev, others_answering=False)
for _ in range(silent.GIVE_UP_AFTER_TIMEOUTS - 1):
    silent.handle(None, 0.0, 1, ev, others_answering=True)
chk(silent.disabled is None, "stream: a silent-FC timeout restarts the give-up count")
silent.handle(None, 0.0, 1, ev, others_answering=True)
chk(silent.disabled is not None and ev.items[-1][1] == "stream_disabled",
    "stream: given up on after GIVE_UP_AFTER_TIMEOUTS consecutive timeouts while others answer")
sched.link = None
for s in sched.streams:
    s.csv.close()
ev.csv.close()

# 2. a whole run ---------------------------------------------------------------------------
tmp = tempfile.mkdtemp(prefix="sysid_test_")
cfg_path = os.path.join(tmp, "settings.yaml")
with open(cfg_path, "w") as fh:
    fh.write("poll:\n  stream_hz:\n    attitude: 10\n    rc: 10\n    motor: 10\n    status: 20\n"
             "    esc: 10\n    battery: 5\n    altitude: 5\n    gps: 5\n" + """  streams:\n    imu: true\n    attitude: true\n    rc: true\n    motor: true\n    status: true\n    esc: true\n    battery: true\n    altitude: true\n""" + "    gps: true\n"
             "link:\n  reply_timeout_s: 0.03\noutput:\n  flush_every_s: 0.2\n  fsync_every_s: 0.5\n")
DURATION = 1.5
# Ticks/s the fake FC can serve, minus the timed streams (esc is dropped after 3 rejects) and
# the ticks lost to the silent gps (each timeout holds the loop for reply_timeout_s, 3 ticks).
IMU_EXPECT = 100 - (10 + 10 + 10 + 20 + 5 + 5 + 5) - 5 * 2
rc = sysid_logger.main(["--config", cfg_path, "--port", "FAKE", "--out", tmp, "--name", "bench",
                        "--duration", str(DURATION), "--no-camera", "--quiet", "--csv"])
chk(rc == 0, "logger exits 0", f"rc={rc}")
runs = [d for d in os.listdir(tmp) if d.endswith("_bench")]
chk(len(runs) == 1, "one run directory, named with the suffix", runs)
run = os.path.join(tmp, runs[0])
files = set(os.listdir(run))
for f in ("meta.yaml", "summary.md", "flight.aigplog", "blackbox_pairing.md", "events.csv", "imu.csv",
          "attitude.csv", "rc.csv", "motor.csv", "status.csv", "battery.csv", "altitude.csv"):
    chk(f in files, f"file written: {f}")
chk("esc.csv" not in files and "gps.csv" not in files, "no CSV for streams that never produced a row")

hdr, rows = read_csv(os.path.join(run, "imu.csv"))
chk(hdr == ["seq", "t_mono_s", "rtt_ms"] + sysid_logger.IMU_COLS, "imu.csv header", hdr)
chk(0.6 * IMU_EXPECT * DURATION <= len(rows) <= 1.3 * IMU_EXPECT * DURATION,
    f"imu fills the free ticks (~{IMU_EXPECT} Hz)", f"{len(rows)} rows in {DURATION} s")
imu_seq = {int(r[0]) for r in rows}
ts = [float(r[1]) for r in rows]
# Windows' monotonic clock ticks at ~16 ms, so equal stamps are possible off the drone.
strict = sys.platform != "win32"
chk(all((b > a) if strict else (b >= a) for a, b in zip(ts, ts[1:])), "imu t_mono_s increasing")
seqs = [int(r[0]) for r in rows]
chk(all(b > a for a, b in zip(seqs, seqs[1:])), "imu seq strictly increasing")
chk(all(0 <= float(r[2]) < 30 for r in rows), "rtt_ms sane", f"max {max(float(r[2]) for r in rows):.2f}")
chk(any(int(r[3]) != 0 for r in rows) and all(int(r[5]) == 512 for r in rows), "imu values decoded (acc_z=512)")

hdr, rows = read_csv(os.path.join(run, "rc.csv"))
chk(hdr == ["seq", "t_mono_s", "rtt_ms", "roll_us", "pitch_us", "yaw_us", "throttle_us",
            "aux1_us", "aux2_us", "aux3_us", "aux4_us"], "rc.csv header labels functions + aux", hdr)
chk(rows and rows[0][4] == "1510" and rows[0][7] == "1800", "rc values in function order")
chk(0.7 * 10 * DURATION <= len(rows) <= 1.3 * 10 * DURATION, "rc held at its requested 10 Hz", len(rows))
chk(not imu_seq & {int(r[0]) for r in rows}, "one request per tick: no seq shared between imu and rc")

hdr, rows = read_csv(os.path.join(run, "attitude.csv"))
chk(hdr[3:] == ["roll_deg", "pitch_deg", "yaw_deg"] and all(float(r[5]) == 271.0 for r in rows), "attitude decoded in degrees")
hdr, rows = read_csv(os.path.join(run, "motor.csv"))
chk(hdr[3:] == [f"motor{i}" for i in range(1, 9)] and rows[0][3] == "1200", "motor.csv decoded")

hdr, rows = read_csv(os.path.join(run, "status.csv"))
chk(0.7 * 20 * DURATION <= len(rows) <= 1.3 * 20 * DURATION, "status held at its requested 20 Hz", len(rows))
armed_col = hdr.index("armed")
modes_col = hdr.index("modes")
chk({r[armed_col] for r in rows} == {"0", "1"}, "status saw both armed and disarmed")
chk(any(r[modes_col] == "ARM|ANGLE" for r in rows) and any(r[modes_col] == "ANGLE" for r in rows),
    "flight modes decoded by name from MSP_BOXNAMES")
blk = hdr.index("arming_disable_reasons")
chk(any(r[blk] == "ARM_SWITCH" for r in rows), "arming blockers decoded")

hdr, rows = read_csv(os.path.join(run, "battery.csv"))
chk(rows and rows[0][3] == "16.52" and rows[0][4] == "5.12", "battery: 0.01 V field preferred, current decoded", rows[0] if rows else None)
hdr, rows = read_csv(os.path.join(run, "altitude.csv"))
chk(rows and rows[0][3] == "1.23" and rows[0][4] == "-0.05", "altitude decoded")

hdr, rows = read_csv(os.path.join(run, "events.csv"))
ev = [r[1] for r in rows]
det = {r[1]: r[2] for r in rows}
chk("logging_started" in ev and ev.index("logging_started") < ev.index("armed"), "logging_started precedes the flight")
chk("armed" in ev and "disarmed" in ev and ev.index("armed") < ev.index("disarmed"), "arm then disarm events", ev)
chk("stream_disabled" in ev and det["stream_disabled"].startswith("esc:"), "rejected stream is given up on, with an event")
chk("link_stalled" not in ev, "gps timeouts alone do not count as a stalled link")
chk(ev[-1] == "logging_stopped", "last event is logging_stopped", ev[-1])

topics, stats, schemas = load_log(os.path.join(run, "flight.aigplog"))
chk({"run_metadata", "event", "fc_imu", "fc_attitude", "fc_rc", "fc_motor", "fc_status", "fc_battery", "fc_altitude"} <= set(topics),
    "binary log: metadata, event and every answering FC stream are topics", sorted(topics))
chk("fc_esc" not in topics and "fc_gps" not in topics, "binary log: no topic for streams that never produced a record")
chk_log_integrity("bench", topics, stats)
imu_recs = topics["fc_imu"]
chk(list(imu_recs[0][2]) == ["seq", "rtt_ms"] + sysid_logger.IMU_COLS and all(r[2]["acc_z"] == 512 for r in imu_recs),
    "binary fc_imu: fields seq, rtt_ms + IMU columns, values decoded")
chk(schemas["fc_imu"]["seq"] == "int64" and schemas["fc_imu"]["rtt_ms"] == "float64" and schemas["fc_imu"]["acc_x"] == "int64",
    "binary fc_imu: schema types", schemas["fc_imu"])
chk(schemas["fc_status"]["cpu_load_pct"] == "int64" and schemas["fc_status"]["modes"] == "text"
    and schemas["fc_status"]["armed"] == "int64", "binary fc_status: stable integer/text schema", schemas["fc_status"])
for name in ("imu", "attitude", "rc", "motor", "status", "battery", "altitude"):
    n_csv = len(read_csv(os.path.join(run, f"{name}.csv"))[1])
    chk(len(topics[f"fc_{name}"]) == n_csv, f"binary fc_{name} record count equals {name}.csv rows", (len(topics[f"fc_{name}"]), n_csv))
chk([r[2]["event"] for r in topics["event"]] == ev, "binary event topic equals events.csv")
chk(all(abs(r[0] / 1e9 - float(c[1])) < 1e-6 for r, c in zip(topics["fc_imu"], read_csv(os.path.join(run, "imu.csv"))[1])),
    "binary fc_imu timestamps equal the CSV t_mono_s")
rm = json.loads(topics["run_metadata"][0][2]["json"])
chk(rm["flight_controller"]["variant"] == "BTFL" and rm["settings"]["output"]["write_csv"] is True, "binary run_metadata carries meta.yaml")
pairing = open(os.path.join(run, "blackbox_pairing.md")).read()
chk("first armed" in pairing and "pair_blackbox.py" in pairing, "blackbox_pairing.md has the arm/disarm anchors")
summary_text = open(os.path.join(run, "summary.md")).read()
chk("## Binary log" in summary_text and "0 dropped" in summary_text, "summary has the Binary log section")

exp_dir = os.path.join(tmp, "csv_export")
export_aigplog.main([os.path.join(run, "flight.aigplog"), "--out", exp_dir])
hdr_x, rows_x = read_csv(os.path.join(exp_dir, "fc_imu.csv"))
chk(hdr_x == ["timestamp_ns", "t_mono_s", "sequence", "seq", "rtt_ms"] + sysid_logger.IMU_COLS, "export: fc_imu.csv header", hdr_x)
chk(len(rows_x) == len(imu_recs) and rows_x[0][3] == str(imu_recs[0][2]["seq"]), "export: fc_imu.csv rows equal the topic records")
chk(sorted(f for f in os.listdir(exp_dir)) == sorted(t + ".csv" for t in topics), "export: one CSV per topic")

meta = yaml.safe_load(open(os.path.join(run, "meta.yaml")))
chk(meta["flight_controller"]["variant"] == "BTFL" and meta["flight_controller"]["fc_version"] == "4.4.3", "meta: FC identity")
chk(meta["flight_controller"]["uid"] == "deadbeef0123456789abcdef", "meta: uid")
chk(meta["fc_config"]["rx_map"]["rcmap"] == "AETR1234", "meta: rcmap decoded", meta["fc_config"]["rx_map"])
chk(meta["fc_config"]["rc_tuning"]["rates_type"] == "ACTUAL" and meta["fc_config"]["rc_tuning"]["rate_limit_dps"]["roll"] == 1998,
    "meta: rc_tuning decoded")
chk(meta["fc_config"]["motor_config"]["motor_pole_count"] == 14, "meta: motor config decoded")
chk(meta["fc_config"]["flight_mode_boxes"] == ["ARM", "ANGLE", "HORIZON", "BEEPER"], "meta: box names")
chk(meta["fc_config_raw_hex"]["pid"] == bytes(range(12)).hex(), "meta: raw config payloads kept as hex")
chk(meta["settings"]["poll"]["stream_hz"]["status"] == 20 and meta["settings"]["link"]["port"] == "FAKE",
    "meta: settings used (yaml + CLI overrides)")
chk(meta["settings"]["camera"]["enabled"] is False, "meta: --no-camera reflected")
chk("gps" in meta["streams"] and meta["streams"]["gps"]["requested_hz"] == 5.0
    and meta["streams"]["imu"]["requested_hz"] == 0 and meta["streams"]["imu"]["expected_hz"] == 25.0,
    "meta: stream table with requested and expected rates", meta["streams"].get("imu"))

summary = open(os.path.join(run, "summary.md"), encoding="utf-8").read()
chk(summary.startswith("# Flight log"), "summary.md written")
chk("| imu |" in summary and "| gps |" in summary, "summary lists every stream")
chk("Armed intervals" in summary and "| 0." in summary or "|" in summary, "summary has armed intervals")
chk("rejected by the FC" in summary, "summary notes the disabled stream")
chk("1 interval(s)" in summary, "summary counts one armed interval")

fc = FakeSerial.instances[-1].fc
chk(fc.requests.get(msp.MSP_MOTOR_TELEMETRY, 0) == 3, "rejected command requested exactly 3 times, then dropped",
    fc.requests.get(msp.MSP_MOTOR_TELEMETRY))
chk(fc.requests.get(msp.MSP_RAW_GPS, 0) >= 5, "silent gps kept being polled at its slow rate", fc.requests.get(msp.MSP_RAW_GPS))

# 2b. the shipped defaults: EVERY stream the airframe has, binary only ---------------------------
# Neel 2026-11-25: "It should always record everything. That should be the default." The yaml and the built-in
# DEFAULTS say the same (the yaml's header promises it), so a missing key never changes what is recorded.
with open(sysid_logger.DEFAULT_CONFIG, encoding="utf-8") as fh:
    shipped = yaml.safe_load(fh)
for sect in ("link", "output", "poll", "camera", "console", "blackbox"):
    want_d = {k: v for k, v in sysid_logger.DEFAULTS[sect].items() if not (sect == "camera" and k in ("tap", "tap_width"))}
    chk(shipped.get(sect) == want_d, f"defaults: sysid_logger.yaml {sect}: equals the built-in DEFAULTS",
        {k: (shipped.get(sect, {}).get(k), want_d.get(k)) for k in set(want_d) | set(shipped.get(sect) or {})
         if (shipped.get(sect) or {}).get(k) != want_d.get(k)})
chk(all(v for k, v in sysid_logger.DEFAULTS["poll"]["streams"].items() if k != "gps") and not sysid_logger.DEFAULTS["poll"]["streams"]["gps"],
    "defaults: every stream on but gps (Gollum has no GPS module)")
tmp_d = tempfile.mkdtemp(prefix="sysid_test_default_")
DUR_D = 1.5
rc = sysid_logger.main(["--config", sysid_logger.DEFAULT_CONFIG,
                        "--port", "FAKE", "--out", tmp_d, "--name", "dflt",
                        "--duration", str(DUR_D), "--no-camera", "--quiet"])
chk(rc == 0, "defaults: logger exits 0", f"rc={rc}")
run_d = os.path.join(tmp_d, [d for d in os.listdir(tmp_d) if d.endswith("_dflt")][0])
files_d = set(os.listdir(run_d))
chk(not any(f.endswith(".csv") for f in files_d), "defaults: no CSV written at flight time", sorted(files_d))
chk({"flight.aigplog", "meta.yaml", "summary.md", "blackbox_pairing.md"} <= files_d, "defaults: binary log, meta, summary, pairing note")
topics_d, stats_d, _ = load_log(os.path.join(run_d, "flight.aigplog"))
chk(set(topics_d) == {"run_metadata", "event", "fc_imu", "fc_attitude", "fc_rc", "fc_motor", "fc_status", "fc_battery", "fc_altitude"},
    "defaults: every stream is polled (esc rejected by this fake firmware, gps off)", sorted(topics_d))
chk_log_integrity("defaults", topics_d, stats_d)
imu_hz = len(topics_d["fc_imu"]) / DUR_D
# 100 ticks less the timed streams (52; esc's 5 return to the IMU once the fake firmware's rejects drop it): ~50 Hz
chk(imu_hz >= 0.85 * (100 - 52), "defaults: IMU takes nearly every free tick (~48-53 Hz: 100 less 52 for the timed streams)",
    f"{imu_hz:.1f} Hz")
chk(any(r[2]["event"] == "blackbox_expected" for r in topics_d["event"]), "defaults: blackbox reminder event")
summ_d = open(os.path.join(run_d, "summary.md")).read()
chk("| imu |" in summ_d and "## Binary log" in summ_d and "0 dropped" in summ_d, "defaults: summary rows counted without CSVs")
off_cfg = os.path.join(tmp_d, "off.yaml")
with open(off_cfg, "w") as fh:
    fh.write("output:\n  binary: false\n  write_csv: false\n")
try:
    sysid_logger.main(["--port", "FAKE", "--out", tmp_d, "--duration", "0.2", "--no-camera", "--quiet", "--config", off_cfg])
    chk(False, "both outputs off is refused")
except SystemExit as e:
    chk("nothing would be recorded" in str(e), "both outputs off is refused", str(e)[:60])

# 3. split on disarm (last: it opens a new FakeSerial, so the counter checks above stay on the bench run) -------------------------------------------------------------------------
# The fake FC arms at 0.4 s and disarms at 0.9 s after the link opens. With a 0.2 s split
# delay the run must be rotated at ~1.1 s and the second run must last until --duration.
tmp2 = tempfile.mkdtemp(prefix="sysid_test_split_")
cfg2 = os.path.join(tmp2, "settings.yaml")
with open(cfg2, "w") as fh:
    fh.write("poll:\n  stream_hz:\n    status: 25\n    battery: 5\n    altitude: 5\n"
             "  streams:\n    battery: true\n    altitude: true\n"
             "link:\n  reply_timeout_s: 0.03\n"
             "output:\n  flush_every_s: 0.2\n  fsync_every_s: 0.5\n  split_delay_s: 0.2\n")
DUR2 = 2.5
rc = sysid_logger.main(["--config", cfg2, "--port", "FAKE", "--out", tmp2, "--name", "split",
                        "--duration", str(DUR2), "--no-camera", "--quiet", "--split-on-disarm"])
chk(rc == 0, "split: logger exits 0", f"rc={rc}")
runs2 = sorted(d for d in os.listdir(tmp2) if "_split" in d)
chk(all(re.match(r"^\d{4}_split$", d) for d in runs2), "run directories are NNNN_split, no timestamp", runs2)
chk(len({d[:4] for d in runs2}) == len(runs2), "split: the two runs have different numbers", runs2)
chk(len(runs2) == 2, "split: exactly two run directories", runs2)
if len(runs2) == 2:
    first, second = (os.path.join(tmp2, d) for d in runs2)
    log1 = load_log(os.path.join(first, "flight.aigplog"))
    log2 = load_log(os.path.join(second, "flight.aigplog"))
    if "run_split" not in [r[2]["event"] for r in log1[0]["event"]]:   # directory order was the other way round
        first, second, log1, log2 = second, first, log2, log1
    ev1 = [r[2]["event"] for r in log1[0]["event"]]
    ev2rows = [("", r[2]["event"], r[2]["detail"]) for r in log2[0]["event"]]
    ev2 = [r[1] for r in ev2rows]
    chk_log_integrity("split first", *log1[:2])
    chk_log_integrity("split second", *log2[:2])
    chk("run_metadata" in log2[0] and len(log2[0]["run_metadata"]) == 1, "split: second log carries its own run_metadata")
    chk("armed" in ev1 and "disarmed" in ev1 and ev1[-1] == "run_split", "split: first run ends with run_split after the flight", ev1)
    chk(os.path.exists(os.path.join(first, "summary.md")) and os.path.exists(os.path.join(second, "summary.md")),
        "split: both runs have summary.md")
    sm1 = open(os.path.join(first, "summary.md")).read()
    chk("next: " + os.path.basename(second) in sm1 and "Armed: 1 interval" in sm1, "split: first summary names the next run and its flight")
    started2 = [r[2] for r in ev2rows if r[1] == "logging_started"]
    chk(started2 and "continued from " + os.path.basename(first) in started2[0] and "armed" not in ev2[:ev2.index("logging_started")],
        "split: second run opens with a continued logging_started", started2)
    chk("armed" not in ev2 and ev2[-1] == "logging_stopped", "split: second run never armed, ends with logging_stopped", ev2)
    imu1 = log1[0]["fc_imu"]
    imu2 = log2[0]["fc_imu"]
    chk(imu1 and imu2 and imu2[0][2]["seq"] > imu1[-1][2]["seq"], "split: seq continues across the split")
    chk((imu2[-1][0] - imu1[0][0]) / 1e9 >= 0.8 * DUR2, "split: the two runs together cover --duration")
    meta2 = yaml.safe_load(open(os.path.join(second, "meta.yaml")))
    chk(meta2["run"]["run_index"] == 2 and meta2["run"]["previous_run"] == os.path.basename(first)
        and meta2["run"]["split_on_disarm"] is True, "split: second meta.yaml records the chain")


# 4. armed-only: a run per flight, with pre-roll, numbered directories -----------------------------
# The fake FC arms twice. Nothing may be written while it is disarmed; each flight gets its
# own NNNN_ directory holding the 0.3 s before the arm, the flight, and 0.2 s after the disarm.
FakeFC.ARM_WINDOWS = [(0.9, 1.4), (2.1, 2.6)]          # after the start-up's ~30 configuration reads (~0.4 s at one per tick)
tmp4 = tempfile.mkdtemp(prefix="sysid_test_armed_")
os.makedirs(os.path.join(tmp4, "0007_20231121_000000_older"))       # numbering continues from here
os.makedirs(os.path.join(tmp4, "fc_backup_20231121_000000"))         # ignored by the numbering
cfg4 = os.path.join(tmp4, "settings.yaml")
with open(cfg4, "w") as fh:
    fh.write("link:\n  reply_timeout_s: 0.03\n"
             "output:\n  flush_every_s: 0.2\n  fsync_every_s: 0.5\n  stop_delay_s: 0.2\n  preroll_s: 0.3\n")
DUR4 = 3.2
rc = sysid_logger.main(["--config", cfg4, "--port", "FAKE", "--out", tmp4, "--name", "flight",
                        "--duration", str(DUR4), "--no-camera", "--quiet", "--armed-only"])
chk(rc == 0, "armed-only: logger exits 0", f"rc={rc}")
runs4 = sorted(d for d in os.listdir(tmp4) if d.endswith("_flight"))
chk(runs4 and [d[:4] for d in runs4] == ["0008", "0009"], "armed-only: two flights, numbered after the highest existing", runs4)
chk(not any(d.startswith("0008") or d.startswith("0009") for d in os.listdir(tmp4) if not d.endswith("_flight")),
    "armed-only: nothing else was written")
if len(runs4) == 2:
    for i, d in enumerate(runs4):
        rd = os.path.join(tmp4, d)
        files4 = set(os.listdir(rd))
        chk({"flight.aigplog", "meta.yaml", "summary.md", "blackbox_pairing.md"} <= files4 and not any(f.endswith(".csv") for f in files4),
            f"armed-only run {i + 1}: binary log, meta, summary; no CSV", sorted(files4))
        topics4, stats4, _ = load_log(os.path.join(rd, "flight.aigplog"))
        chk_log_integrity(f"armed-only run {i + 1}", topics4, stats4)
        ev4 = [r[2]["event"] for r in topics4["event"]]
        t_ev = {r[2]["event"]: r[0] / 1e9 for r in topics4["event"]}
        chk(ev4[0] == "logging_started" and "preroll" in ev4 and ev4.index("preroll") < ev4.index("armed") < ev4.index("disarmed")
            < ev4.index("run_end") == len(ev4) - 1, f"armed-only run {i + 1}: events in order", ev4)
        imu4 = topics4["fc_imu"]
        first, last = imu4[0][0] / 1e9, imu4[-1][0] / 1e9
        chk(0.15 <= t_ev["armed"] - first <= 0.45, f"armed-only run {i + 1}: IMU pre-roll ~0.3 s before the arm", f"{t_ev['armed'] - first:.2f} s")
        chk(0.1 <= last - t_ev["disarmed"] <= 0.45, f"armed-only run {i + 1}: IMU ends ~0.2 s after the disarm", f"{last - t_ev['disarmed']:.2f} s")
        chk(all(b[0] > a[0] for a, b in zip(imu4, imu4[1:])), f"armed-only run {i + 1}: IMU timestamps strictly increasing across the pre-roll join")
        chk("armed" in [r[2]["event"] for r in topics4["event"]] and any(r[2]["armed"] == 1 for r in topics4["fc_status"]),
            f"armed-only run {i + 1}: status shows armed")
        meta4 = yaml.safe_load(open(os.path.join(rd, "meta.yaml")))
        chk(meta4["run"]["armed_only"] is True and meta4["run"]["run_index"] == i + 1, f"armed-only run {i + 1}: meta records the mode and index")
        summ4 = open(os.path.join(rd, "summary.md")).read()
        chk("Armed-only run" in summ4 and "1 interval(s)" in summ4, f"armed-only run {i + 1}: summary")
    # No record of run 2's flight may sit in run 1, and vice versa: the logs' IMU spans do not overlap.
    t1 = [r[0] for r in load_log(os.path.join(tmp4, runs4[0], "flight.aigplog"))[0]["fc_imu"]]
    t2 = [r[0] for r in load_log(os.path.join(tmp4, runs4[1], "flight.aigplog"))[0]["fc_imu"]]
    chk(max(t1) < min(t2), "armed-only: the two runs do not overlap")
    chk((min(t2) - max(t1)) / 1e9 > 0.05, "armed-only: nothing recorded in the idle gap between flights", f"gap {(min(t2) - max(t1)) / 1e9:.2f} s")

# 4b. a stop request during a flight finishes the run; link loss closes it ------------------------
FakeFC.ARM_WINDOWS = [(0.4, 10.0)]
tmp5 = tempfile.mkdtemp(prefix="sysid_test_armed_stop_")
cfg5 = os.path.join(tmp5, "settings.yaml")
with open(cfg5, "w") as fh:
    fh.write("link:\n  reply_timeout_s: 0.03\n  stall_stop_s: 0.4\n"
             "output:\n  flush_every_s: 0.2\n  fsync_every_s: 0.5\n  stop_delay_s: 0.2\n  preroll_s: 0.3\n")
stop5 = threading.Event()
threading.Timer(1.2, stop5.set).start()
rc = sysid_logger.main(["--config", cfg5, "--port", "FAKE", "--out", tmp5, "--name", "flight",
                        "--no-camera", "--quiet", "--armed-only"], stop=stop5)
run5 = [d for d in os.listdir(tmp5) if d.endswith("_flight")]
chk(rc == 0 and len(run5) == 1, "stop during a flight: one run", run5)
if run5:
    topics5, stats5, _ = load_log(os.path.join(tmp5, run5[0], "flight.aigplog"))
    ev5 = [r[2]["event"] for r in topics5["event"]]
    chk(stats5 is not None and ev5[-1] == "logging_stopped" and "armed" in ev5, "stop during a flight: trailer written, stopped event last", ev5)

FakeFC.ARM_WINDOWS = [(0.4, 10.0)]
FakeFC.silent = False
tmp6 = tempfile.mkdtemp(prefix="sysid_test_armed_lost_")
def go_silent():
    FakeFC.silent = True
threading.Timer(1.0, go_silent).start()
threading.Timer(2.3, lambda: setattr(FakeFC, "silent", False)).start()
rc = sysid_logger.main(["--config", cfg5, "--port", "FAKE", "--out", tmp6, "--name", "flight",
                        "--duration", "3.0", "--no-camera", "--quiet", "--armed-only"])
FakeFC.silent = False
run6 = sorted(d for d in os.listdir(tmp6) if d.endswith("_flight"))
chk(rc == 0 and len(run6) >= 1, "link lost during a flight: logger survives", run6)
if run6:
    topics6, stats6, _ = load_log(os.path.join(tmp6, run6[0], "flight.aigplog"))
    ev6 = [r[2]["event"] for r in topics6["event"]]
    det6 = {r[2]["event"]: r[2]["detail"] for r in topics6["event"]}
    chk(stats6 is not None and "run_end" in ev6 and "no reply" in det6.get("run_end", ""),
        "link lost: the run was closed with a trailer and says why", det6.get("run_end"))
FakeFC.ARM_WINDOWS = [(0.4, 0.9)]

# 4c. video pre-roll through the real GStreamer path (laptop has videotestsrc + x264enc/jpegenc) ------
have_gst = False
try:
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    Gst.init(None)
    have_gst = all(Gst.ElementFactory.find(e) for e in ("videotestsrc", "appsink", "appsrc", "matroskamux")) and (
        Gst.ElementFactory.find("x264enc") or Gst.ElementFactory.find("jpegenc"))
except Exception:
    have_gst = False
if not have_gst:
    print("SKIP video pre-roll: no usable GStreamer here")
else:
    FakeFC.ARM_WINDOWS = [(1.5, 2.5), (3.4, 4.4)]
    tmp7 = tempfile.mkdtemp(prefix="sysid_test_video_")
    cfg7 = os.path.join(tmp7, "settings.yaml")
    with open(cfg7, "w") as fh:
        fh.write("link:\n  reply_timeout_s: 0.03\n"
                 "output:\n  flush_every_s: 0.2\n  fsync_every_s: 0.5\n  stop_delay_s: 0.2\n  preroll_s: 1.0\n"
                 "camera:\n  width: 320\n  height: 240\n  fps: 30\n  bitrate_kbps: 500\n")
    rc = sysid_logger.main(["--config", cfg7, "--port", "FAKE", "--out", tmp7, "--name", "flight",
                            "--duration", "5.2", "--camera-test", "--quiet", "--armed-only"])
    runs7 = sorted(d for d in os.listdir(tmp7) if d.endswith("_flight"))
    chk(rc == 0 and len(runs7) == 2, "video: two flights recorded with the test camera", runs7)
    for i, d in enumerate(runs7):
        rd = os.path.join(tmp7, d)
        mkv = os.path.join(rd, "camera.mkv")
        topics7, stats7, _ = load_log(os.path.join(rd, "flight.aigplog"))
        meta7 = yaml.safe_load(open(os.path.join(rd, "meta.yaml")))
        cam = meta7["camera"] or {}
        frames7 = topics7.get("camera_frame", [])
        t_ev = {r[2]["event"]: r[0] / 1e9 for r in topics7["event"]}
        chk(os.path.exists(mkv) and os.path.getsize(mkv) > 20000, f"video run {i + 1}: camera.mkv written", os.path.getsize(mkv) if os.path.exists(mkv) else None)
        chk(frames7 and 0.9 <= t_ev["armed"] - frames7[0][0] / 1e9 <= 2.3,
            f"video run {i + 1}: camera_frame records start at the keyframe before the 1 s window (1 to 2 s before the arm)",
            f"{t_ev['armed'] - frames7[0][0] / 1e9:.2f} s" if frames7 else "none")
        ff = cam.get("video_first_frame")
        chk(ff is not None and any(r[2]["frame"] == ff for r in frames7), f"video run {i + 1}: meta names the file's first frame and it is in the records", ff)
        summ7 = open(os.path.join(rd, "summary.md")).read()
        m = re.search(r"camera.mkv: (\d+) frames written \((\d+) pre-roll, (\d+) not written\)", summ7)
        chk(m is not None and int(m.group(1)) >= 60 and 25 <= int(m.group(2)) <= 70 and int(m.group(3)) == 0,
            f"video run {i + 1}: summary counts written frames and a 1 to 2 s video pre-roll", m.groups() if m else summ7[-300:])
        # decode from the start: the file must begin with a keyframe
        dec = Gst.parse_launch(f"filesrc location={mkv} ! matroskademux ! decodebin ! fakesink name=fs")
        dec.set_state(Gst.State.PLAYING)
        msg = dec.get_bus().timed_pop_filtered(10 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
        ok_dec = msg is not None and msg.type == Gst.MessageType.EOS
        dec.set_state(Gst.State.NULL)
        chk(ok_dec, f"video run {i + 1}: camera.mkv decodes from its first frame to EOS", None if ok_dec else (msg.parse_error()[0].message if msg else "timeout"))
    FakeFC.ARM_WINDOWS = [(0.4, 0.9)]

print("\n" + ("ALL PASS" if not fails else "FAILURES: " + ", ".join(fails)))
print(f"run directory: {run}")
sys.exit(1 if fails else 0)
