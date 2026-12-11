#!/usr/bin/env python3
"""piloted_velocity.py -- a piloted flight's velocity from its own camera, for the plant check (tools/sysid/plant_compare.py).

    python3 -s tools/sysid/piloted_velocity.py ~/flightlogs/gollum/0210_pilot_fast                 replay, track, then plant_compare
    python3 -s tools/sysid/piloted_velocity.py RUN --detector-mode v3 --no-plant-compare            V3 (no models needed), track only
    python3 -s tools/sysid/piloted_velocity.py RUN --track-only                                    the track again from an earlier replay

A piloted flight is recorded by onboard/sysid_logger.py (read-only to the FC: MSP polls, camera.mkv, flight.aigplog, meta.yaml) and
has no estimator: the board ran no stack. Its velocity is made here, offline, by the flight's own C++ graph:

  1. the REPLAY: `ros2 launch aigp_nodes look.launch.py run:=RUNFILE replay:=RUN piloted:=true detector_mode:=MODE` -- log_replay_node
     plays the recorded FC records (read by field name: sysid_logger's layout), the camera is the recorded camera.mkv, the mode's gate
     nodes, the estimator and its map fusion, the logger, and look_node, which seeds the estimator from the first still seconds (the
     drone on the pad, untouched), starts the course fusion there (START_MAP: the start box is the map's origin, the seed's yaw the run
     file's spawn yaw, the pad's camera pitch and the start pose from the init gate) and stands in for the sequencer's control tick and
     liftoff rule (look_node.cpp, fuse_map). Nothing in that graph can command anything; no port is opened. Real time.
  2. the TRACK: the replay's `est` records (the filter after the IMU predict and every fused gate fix), moved back onto the recording's
     own clock (the replayed IMU records matched to the recording's), as OUT/replay_vision_track.csv: t_mono_s, p_n p_e p_d, v_n v_e v_d,
     roll_deg pitch_deg yaw_deg, sig_p sig_v (the filter's own 1-sigma: position, velocity), armed, fix_age_s (s since the last ACCEPTED,
     ranged gate fix; empty before the first) and fixes_1s (those in the second before). Nothing is filled in or smoothed: where no gate
     was fixed the velocity is the IMU's own integral and fix_age_s says so; plant_compare trusts a sample only within --max-fix-age of
     a fix and with sig_p <= its --sigma-max.
  3. plant_compare.py RUN --track OUT/replay_vision_track.csv --out OUT/plant_compare (unless --no-plant-compare).

The pose. A flight's fusion gets its course pose ON THE PAD: the start box is the map's origin, and the first clean sightings of the
init gate (the run file's --gate-map-init-gate, gate 1) give the start pose (and the pad's camera pitch). This replay does the same, so
the pilot must start on the start pad (or anywhere the init gate is in clear view within ~12 m, still for the first seconds). A start
pose the flight would have refused is printed; with no clean init-gate sighting before the liftoff the fusion starts LOST and the
relocaliser places the drone from the first gates it sees (said, and the track's sigma shows it).

OUT is RUN/vision_replay/ by default (plant_compare finds the track there without --track); --out elsewhere for a run that must not be
written to. Offline analysis (Python); the graph it runs is the flight's C++. It reads no environment variable and sets none.
"""
import argparse
import bisect
import csv
import json
import math
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "onboard"))

from topic_log import iter_records  # noqa: E402

MODES = ("ml_gsc", "v3_gsc", "v3", "ml", "v1pv2_gsc")      # ml and v1pv2_gsc since 2026-12-06
TRACK_COLS = ("t_mono_s", "p_n", "p_e", "p_d", "v_n", "v_e", "v_d", "roll_deg", "pitch_deg", "yaw_deg", "sig_p", "sig_v", "armed",
              "fix_age_s", "fixes_1s")
SPEED_EDGES = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, math.inf)
IMU_KEYS = (("ax", "acc_x"), ("ay", "acc_y"), ("az", "acc_z"), ("gx", "gyro_x"), ("gy", "gyro_y"), ("gz", "gyro_z"))


# ------------------------------------------------------------------------------------------------ pure parts (tested) ----
def records(log, topics):
    """{topic: [(t, {field: value})]} of the DATA records of `topics` in a flight.aigplog, in file order"""
    out = {t: [] for t in topics}
    for r in iter_records(log, on_truncated="stop"):
        if r["type"] == "data" and r["topic"] in out:
            out[r["topic"]].append((r["timestamp_ns"] * 1e-9, dict(zip(r["fields"], r["values"]))))
    return out


def imu_key(v):
    """an fc_imu record's six counts, whichever recorder wrote it (the stack: ax..gz; sysid_logger: acc_x..gyro_z)"""
    return tuple(int(v[a] if a in v else v[b]) for a, b in IMU_KEYS)


def clock_offset(rec_imu, rep_imu, n=40):
    """session time - recording time: the replay's fc_imu records are the recording's, replayed in order on the session clock
    (log_replay_node: session = t_start + recorded - rec_t0, so the offset is one constant). Found by matching a run of n consecutive
    IMU samples (their counts) and checked on every matched pair; raises when none matches or the offset is not constant."""
    if len(rep_imu) < n or len(rec_imu) < n:
        raise ValueError(f"too few IMU records to match the clocks (recording {len(rec_imu)}, replay {len(rep_imu)})")
    rk = [imu_key(v) for _, v in rec_imu]
    pk = [imu_key(v) for _, v in rep_imu]
    at = {}
    for j, k in enumerate(rk):
        at.setdefault(k, []).append(j)
    for s in range(0, min(len(pk) - n, 2000)):
        probe = pk[s:s + n]
        hits = [j for j in at.get(probe[0], ()) if rk[j:j + n] == probe]
        if len(hits) == 1:
            j = hits[0]
            m = min(len(pk) - s, len(rk) - j)
            d = [rep_imu[s + k][0] - rec_imu[j + k][0] for k in range(m) if pk[s + k] == rk[j + k]]
            d.sort()
            off = d[len(d) // 2]
            if d[-1] - d[0] > 0.002:
                raise ValueError(f"the replay's clock is not one offset from the recording's (spread {d[-1] - d[0]:.4f} s)")
            return off
    raise ValueError("the replay's IMU records match nowhere in the recording's")


def build_track(est, fixes, offset):
    """the track rows: est [(t_session, {px..})], fixes sorted session times of accepted ranged gate fixes; t_mono_s on the recording's
    clock (t_session - offset). fix_age_s None before the first fix."""
    rows = []
    for t, v in est:
        k = bisect.bisect_right(fixes, t)
        age = (t - fixes[k - 1]) if k > 0 else None
        n1 = k - bisect.bisect_left(fixes, t - 1.0)
        rows.append(dict(t_mono_s=t - offset, p_n=v["px"], p_e=v["py"], p_d=v["pz"], v_n=v["vx"], v_e=v["vy"], v_d=v["vz"],
                         roll_deg=v["roll_deg"], pitch_deg=v["pitch_deg"], yaw_deg=v["yaw_deg"], sig_p=v["sig_p"], sig_v=v["sig_v"],
                         armed=int(v["armed"]), fix_age_s=age, fixes_1s=n1))
    return rows


def accepted_fixes(mapgate):
    """session capture times of the fusion's ACCEPTED, ranged rows (bearing-only rows fix no range), each capture once, sorted"""
    return sorted({v["t_cap"] for _, v in mapgate if int(v.get("accepted", 0)) == 1 and int(v.get("bearing", 0)) == 0})


def armed_windows(status):
    """[(t0, t1)] where the recording's FC reported armed (fc_status, recording clock)"""
    out, t0 = [], None
    for t, v in status:
        a = int(v.get("armed", 0)) == 1
        if a and t0 is None:
            t0 = t
        elif not a and t0 is not None:
            out.append((t0, t))
            t0 = None
    if t0 is not None and status:
        out.append((t0, status[-1][0]))
    return out


def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100.0 * (len(xs) - 1))))]


def summary(rows, windows, max_fix_age, sigma_max, fixes_rec):
    """the coverage of the track inside the armed windows: what plant_compare will be able to trust"""
    def armed_at(t):
        return any(a <= t <= b for a, b in windows)
    arm = [r for r in rows if armed_at(r["t_mono_s"])]
    ok = [r for r in arm if r["fix_age_s"] is not None and r["fix_age_s"] <= max_fix_age and r["sig_p"] <= sigma_max]
    sp = [math.hypot(r["v_n"], r["v_e"]) for r in ok]
    dt = (sum(b - a for a, b in windows) / len(arm)) if arm else 0.0
    armed_s = sum(b - a for a, b in windows)
    fx = [t for t in fixes_rec if armed_at(t)]
    gaps, prev = [], None
    for a, b in windows:
        prev = a
        for t in [t for t in fx if a <= t <= b] + [b]:
            gaps.append(t - prev)
            prev = t
    bins = []
    for lo, hi in zip(SPEED_EDGES[:-1], SPEED_EDGES[1:]):
        bins.append((lo, hi, sum(1 for s in sp if lo <= s < hi) * dt))
    return dict(armed_s=armed_s, samples=len(arm), trusted=len(ok), trusted_s=len(ok) * dt, fixes=len(fx),
                fixes_per_s=(len(fx) / armed_s) if armed_s > 0 else float("nan"), longest_gap_s=max(gaps) if gaps else float("nan"),
                speed_p50=pct(sp, 50), speed_p95=pct(sp, 95), speed_max=max(sp) if sp else float("nan"),
                sig_p_p50=pct([r["sig_p"] for r in ok], 50), sig_p_p95=pct([r["sig_p"] for r in ok], 95),
                sig_v_p50=pct([r["sig_v"] for r in ok], 50), sig_v_p95=pct([r["sig_v"] for r in ok], 95), speed_bins=bins)


def summary_text(s, max_fix_age, sigma_max):
    f = lambda x, d=2: "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"   # noqa: E731
    lines = [f"armed {f(s['armed_s'], 1)} s: {s['fixes']} accepted gate fixes ({f(s['fixes_per_s'], 1)}/s), longest time without one "
             f"{f(s['longest_gap_s'])} s",
             f"trusted (within {max_fix_age:g} s of a fix, sig_p <= {sigma_max:g} m): {s['trusted']} of {s['samples']} est samples, "
             f"{f(s['trusted_s'], 1)} s",
             f"horizontal speed over the trusted samples: p50 {f(s['speed_p50'])}, p95 {f(s['speed_p95'])}, max {f(s['speed_max'])} m/s",
             f"sigma over the trusted samples: position p50 {f(s['sig_p_p50'], 3)} / p95 {f(s['sig_p_p95'], 3)} m, velocity p50 "
             f"{f(s['sig_v_p50'], 3)} / p95 {f(s['sig_v_p95'], 3)} m/s",
             "seconds by speed: " + ", ".join(f"{lo:g}-{hi:g}: {f(v, 1)}" if math.isfinite(hi) else f"{lo:g}+: {f(v, 1)}"
                                              for lo, hi, v in s["speed_bins"])]
    return "\n".join(lines)


def write_track(path, rows):
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(TRACK_COLS)
        for r in rows:
            w.writerow(["" if r[c] is None else (f"{r[c]:.6f}" if c == "t_mono_s" else (r[c] if isinstance(r[c], int) else f"{r[c]:.5g}"))
                        for c in TRACK_COLS])


def run_file_text(drone, profile, runs_dir, ros_domain=None, tilt=None, fc_dump=None):
    """the run file the replay's bundle is made from (as tools/look_eval.py's): the drone, its flight profile, the replay's runs dir,
    and (`tilt`) the camera tilt the drone WAS FLOWN with when it is not the profile's (the detector's mount tilt and the pad's check
    are the run file's camera_tilt_planned_deg: a camera mounted 0 deg up replayed at the profile's 25 sees no gate where it is). The
    detector mode is typed (detector_mode:=), never written here."""
    lines = ["# tools/sysid/piloted_velocity.py: the flight profile a piloted flight is replayed with (never flown from here)",
             f"drone: {drone}", f"profile: {profile}", "console: all", f"runs_dir: {runs_dir}"]
    if fc_dump:
        lines.append(f"fc_dump: {fc_dump}")
    if tilt is not None:
        sys.path.insert(0, os.path.join(REPO, "onboard"))
        from seqlib import tilt_tables
        _, table = tilt_tables.resolve(tilt, None)      # the profile's table is another tilt's: the bundle refuses the pair
        lines += [f"camera_tilt_planned_deg: {tilt:g}   # the camera tilt this piloted flight was flown with",
                  f"course_se3_table: {os.path.join(REPO, table) if not os.path.isabs(table) else table}   # its table (nothing here flies it)",
                  "params:", f"  DET_CAMERA_TILT_DEG: {tilt:g}   # the detectors' mount tilt = the planned tilt, as runs/course.yaml sets it"]
    if ros_domain is not None:
        lines += ["ros:", f"  domain_id: {int(ros_domain)}"]
    return "\n".join(lines) + "\n"


def drone_of(run_dir, given):
    """the drone: --drone, else the meta.yaml's recording.drone (manual_flight.py: the board's ~/.drone_name, then its run file's), else
    its run.host (a plain sysid_logger.py run: the board's host name)"""
    if given:
        return given
    p = os.path.join(run_dir, "meta.yaml")
    if os.path.isfile(p):
        import yaml
        m = yaml.safe_load(open(p, encoding="utf-8")) or {}
        rec = (m.get("recording") or {}).get("drone") or {}
        d = rec.get("board") or rec.get("run_file") or (m.get("run") or {}).get("host")
        if d:
            return str(d)
    raise SystemExit("piloted_velocity: no --drone, and no recording.drone or run.host in the run's meta.yaml")


def tilt_of(run_dir, given):
    """the camera tilt the flight was flown with: --camera-tilt-deg (an explicit override), else what the run's meta.yaml recorded
    (onboard/manual_flight.py: recording.camera_tilt.deg, the tilt of the committed run file it recorded with), else None (the profile's)"""
    if given is not None:
        return given
    p = os.path.join(run_dir, "meta.yaml")
    if os.path.isfile(p):
        import yaml
        ct = (((yaml.safe_load(open(p, encoding="utf-8")) or {}).get("recording") or {}).get("camera_tilt") or {})
        t = ct.get("deg", ct.get("planned_deg"))
        if t is not None:
            return float(t)
    return None


def check_run(run_dir):
    for f in ("flight.aigplog", "camera.mkv"):
        if not os.path.isfile(os.path.join(run_dir, f)):
            raise SystemExit(f"piloted_velocity: {run_dir} has no {f} (a sysid_logger run with the camera on)")


# ------------------------------------------------------------------------------------------------ the replay ----
def replay(a, run_dir, out, drone):
    rep = os.path.join(out, "replay")
    shutil.rmtree(rep, ignore_errors=True)
    os.makedirs(os.path.join(rep, "runs"))
    rf = os.path.join(rep, "run.yaml")
    open(rf, "w", encoding="utf-8", newline="\n").write(run_file_text(drone, a.profile, os.path.join(rep, "runs"),
                                                                        a.ros_domain, tilt_of(run_dir, a.camera_tilt_deg), a.fc_dump))
    ws = a.ws_setup or os.path.join(REPO, "ros2_ws", "install", "setup.bash")
    launch = (f"ros2 launch aigp_nodes look.launch.py run:='{rf}' detector_mode:={a.detector_mode} probe:=false replay:='{run_dir}' "
              f"look_s:=0 piloted:=true")
    log = os.path.join(rep, "replay.log")
    print(f"piloted_velocity: replaying {run_dir} through the {a.detector_mode} graph in real time (log {log})", flush=True)
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run(["bash", "-c", f"source {a.ros_setup} && source {ws} && cd '{REPO}' && {launch}"], stdout=fh,
                            stderr=subprocess.STDOUT, timeout=a.timeout_s).returncode
    got = sorted(d for d in (os.path.join(rep, "runs", x) for x in os.listdir(os.path.join(rep, "runs")))
                 if os.path.isfile(os.path.join(d, "flight.aigplog")))
    if not got:
        raise SystemExit(f"piloted_velocity: the replay wrote no run (launch exit {rc}; {log})")
    return got[-1]


def events_of(rep_run):
    p = os.path.join(rep_run, "events.txt")
    if not os.path.isfile(p):
        return []
    keep = ("look_seed", "map_init", "start_pose", "camera_pitch", "liftoff", "reloc", "FAIL", "warn", "lost_exit")
    return [ln.rstrip() for ln in open(p, encoding="utf-8", errors="replace") if any(k in ln for k in keep)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="the piloted run's folder (sysid_logger: flight.aigplog, camera.mkv, meta.yaml)")
    ap.add_argument("--out", default=None, help="default RUN/vision_replay")
    ap.add_argument("--drone", default=None, help="default the run's meta.yaml: recording.drone (manual_flight.py), else run.host")
    ap.add_argument("--fc-dump", default=None, help="the FC dump the replay's bundle reads, as a run file's fc_dump: (needed only when the "
                    "drone has several under onboard/fc_config/)")
    ap.add_argument("--profile", default="course", help="the flight profile the replay's bundle builds on (runs/<profile>.yaml; its map, "
                    "init gate, spawn yaw, camera timing): the course the pilot flew")
    ap.add_argument("--camera-tilt-deg", type=float, default=None, help="deg up: an explicit override of the camera tilt the flight was "
                    "FLOWN with. Default: the tilt in the run's meta.yaml (recording.camera_tilt, from the committed run file manual_flight.py "
                    "recorded with; none recorded: the profile's camera_tilt_planned_deg, course: 25). It is the detector's mount tilt; the pad pitch measures "
                    "the rest. A tilt with no heading table (courses/pq1/traj_loop21_yaw_tilts.json, 0-45 in 5s) is refused")
    ap.add_argument("--detector-mode", choices=MODES, default="ml_gsc", help="the gate nodes (ml_gsc, the flight's, needs its models and "
                    "engines: docs/runbooks/get-the-models.md; v3 needs none)")
    ap.add_argument("--ros-domain", type=int, default=None, help="the replay's ROS domain, apart from any other graph on this machine")
    ap.add_argument("--ros-setup", default="/opt/ros/humble/setup.bash")
    ap.add_argument("--ws-setup", default=None, help="the built workspace's install/setup.bash (default ros2_ws/install/setup.bash here)")
    ap.add_argument("--timeout-s", type=float, default=3600.0, help="the replay's wall-clock limit")
    ap.add_argument("--track-only", action="store_true", help="no replay: the track from OUT/replay's newest run")
    ap.add_argument("--max-fix-age", type=float, default=0.5, help="s: the trust window after a gate fix (also handed to plant_compare). "
                    "A fix here, in fix_age_s and in fixes_1s is an accepted RANGED one: bearing-only rows, GSC's partial ones too, are not counted")
    ap.add_argument("--sigma-max", type=float, default=0.5, help="m: plant_compare's position sigma limit (the summary uses it too)")
    ap.add_argument("--no-plant-compare", action="store_true")
    ap.add_argument("--plant-compare-args", default="", help="more plant_compare.py flags, one string (e.g. '--mode rate --no-plot')")
    a = ap.parse_args(argv)
    run_dir = os.path.abspath(os.path.expanduser(a.run))
    check_run(run_dir)
    out = os.path.abspath(os.path.expanduser(a.out or os.path.join(run_dir, "vision_replay")))
    os.makedirs(out, exist_ok=True)
    drone = drone_of(run_dir, a.drone)
    if a.track_only:
        runs = os.path.join(out, "replay", "runs")
        got = sorted(os.path.join(runs, x) for x in os.listdir(runs)) if os.path.isdir(runs) else []
        if not got:
            raise SystemExit(f"piloted_velocity: --track-only, and {runs} holds no replay")
        rep_run = got[-1]
    else:
        rep_run = replay(a, run_dir, out, drone)
    rec = records(os.path.join(run_dir, "flight.aigplog"), ("fc_imu", "fc_status"))
    rp = records(os.path.join(rep_run, "flight.aigplog"), ("fc_imu", "est", "mapgate"))
    if not rp["est"]:
        raise SystemExit(f"piloted_velocity: the replay {rep_run} has no est records (no IMU replayed, or the estimator never seeded)")
    off = clock_offset(rec["fc_imu"], rp["fc_imu"])
    fixes = accepted_fixes(rp["mapgate"])
    rows = build_track(rp["est"], fixes, off)
    track = os.path.join(out, "replay_vision_track.csv")
    write_track(track, rows)
    win = armed_windows(rec["fc_status"])
    s = summary(rows, win, a.max_fix_age, a.sigma_max, [t - off for t in fixes])
    text = summary_text(s, a.max_fix_age, a.sigma_max)
    ev = events_of(rep_run)
    report = (f"piloted_velocity: {run_dir}\n  replay {rep_run} ({a.detector_mode}); session - recording clock {off:.6f} s\n  track "
              f"{track}: {len(rows)} est samples\n" + "".join(f"  event: {e}\n" for e in ev) + "".join(f"  {ln}\n" for ln in text.splitlines()))
    print(report, flush=True)
    open(os.path.join(out, "piloted_velocity.txt"), "w", encoding="utf-8", newline="\n").write(report)
    json.dump(dict(run=run_dir, replay=rep_run, detector_mode=a.detector_mode, offset_s=off, events=ev, **s),
              open(os.path.join(out, "piloted_velocity.json"), "w", encoding="utf-8"), indent=1, default=str)
    if a.no_plant_compare:
        return 0
    import shlex
    cmd = [sys.executable, "-s", os.path.join(HERE, "plant_compare.py"), run_dir, "--drone", drone, "--track", track, "--max-fix-age", str(a.max_fix_age),
           "--sigma-max", str(a.sigma_max), "--out", os.path.join(out, "plant_compare")] + shlex.split(a.plant_compare_args)
    print("piloted_velocity: " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
