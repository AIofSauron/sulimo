#!/usr/bin/env python3
"""The recorded runs as a table: what each one is, what it carries, and the FC configuration it flew.

    python3 -s tools/sysid/manifest.py --drone gollum --out tools/sysid/manifest_gollum.csv         --fc-config ../AIGP-Physical-Qualifier/jetson-mirror/target/gollum/fc_config/gollum

The simulator's fits and scores (docs/architecture/simulator.md) pick runs from this table: a fit
and its held-out score must not share a session or an FC configuration. One row per run folder
under <flightlogs>/<drone>/ (tools/localcfg.py, or --flightlogs):

  run, kind        the folder's number and name (`0160`, `auto`)
  boot             the board's boot the run was recorded in, counted from the first run: the board
                   has no clock, so its wall-clock dates restart every boot and mean nothing, but
                   its monotonic clock runs from boot -- a run that starts earlier on it than the
                   one before is a new boot. The session proxy: one boot, one pack, one sitting
  t0_mono_s        when the run started, on that boot's monotonic clock
  fc_dump          the saved dump the run read (events.txt or meta.json), '' when it names none
                   (the sysid logger's piloted runs read none)
  acc_lpf_hz       the dump's `acc_lpf_hz`, read from the dump where --fc-config finds it by name
                   (this repo's onboard/fc_config, the PQ1 repo's jetson-mirror copies), else from
                   its name (`..._acclpf100`), else ''
  serial_hz        the dump's `serial_update_rate_hz`, '' when the dump is not found
  csv              the csv/ files it has (imu, att, rc, status, batt, esc, motor, cmd, est, map)
  armed_s          the FC's armed time (meta), '' when not recorded
  phases           the sequence's phases reached, in order (events.txt)
  strike, end      a strike event's text, and why the run ended
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import localcfg  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CSV_SHORT = {"fc_imu": "imu", "fc_attitude": "att", "fc_rc": "rc", "fc_status": "status", "fc_battery": "batt",
             "fc_esc": "esc", "fc_motor": "motor", "cmd": "cmd", "est": "est", "mapgate": "map"}


def read_text(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def meta_of(d):
    """(t0_mono_s, armed_s, dump, end) from meta.json (the sequence) or meta.yaml (the sysid logger)."""
    t0 = armed = dump = end = ""
    mj = os.path.join(d, "meta.json")
    if os.path.isfile(mj):
        try:
            m = json.load(open(mj, encoding="utf-8"))
        except ValueError:
            m = {}
        ns = (m.get("log") or {}).get("created_monotonic_ns")
        t0 = "%.1f" % (ns * 1e-9) if ns else ""
        armed = "%.1f" % m["armed_s"] if isinstance(m.get("armed_s"), (int, float)) else ""
        oc = m.get("override_config") or []
        mm = re.search(r"from (\S+?/dump_all\.txt)", str(oc[1]) if len(oc) > 1 else "")
        dump = mm.group(1) if mm else ""
        end = m.get("end_reason") or ""
    my = read_text(os.path.join(d, "meta.yaml"))
    if my and not t0:
        mm = re.search(r"t_mono_s_at_start:\s*([\d.]+)", my)
        t0 = "%.1f" % float(mm.group(1)) if mm else ""
    return t0, armed, dump, end


def events_of(d):
    """(phases, strike, dump) from events.txt."""
    ev = read_text(os.path.join(d, "events.txt"))
    phases = []
    for p in re.findall(r"^\s*[\d.]+\s+phase\s+(\w+)", ev, re.M):
        if not phases or phases[-1] != p:
            phases.append(p)
    st = re.search(r"^\s*[\d.]+\s+strike\s+(.*)$", ev, re.M)
    dm = re.search(r"saved dump (\S+?/dump_all\.txt)", ev)
    return " ".join(phases), st.group(1).strip() if st else "", dm.group(1) if dm else ""


def dump_settings(name, dirs):
    """{acc_lpf_hz, serial_hz} of the dump folder `name`, from the first of `dirs` that has it."""
    for d in dirs:
        text = read_text(os.path.join(d, name, "dump_all.txt"))
        if text:
            get = lambda k: (re.search(r"^set %s = (\d+)" % k, text, re.M) or [None, ""])[1]  # noqa: E731
            return {"acc_lpf_hz": get("acc_lpf_hz"), "serial_hz": get("serial_update_rate_hz")}
    m = re.search(r"acclpf(\d+)", name)
    return {"acc_lpf_hz": m.group(1) if m else "", "serial_hz": ""}


def rows(root, drone, dump_dirs):
    out, boot, last_t0 = [], 0, None
    for d in sorted(glob.glob(os.path.join(root, drone, "[0-9][0-9][0-9][0-9]_*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        t0, armed, dump, end = meta_of(d)
        phases, strike, edump = events_of(d)
        dump = dump or edump
        if t0:
            if last_t0 is not None and float(t0) < last_t0:
                boot += 1
            last_t0 = float(t0)
        name_d = os.path.basename(os.path.dirname(dump)) if dump else ""
        fc = dump_settings(name_d, dump_dirs) if name_d else {"acc_lpf_hz": "", "serial_hz": ""}
        have = [CSV_SHORT[k] for k in CSV_SHORT if os.path.isfile(os.path.join(d, "csv", k + ".csv"))]
        out.append({"run": name[:4], "kind": name[5:], "boot": boot if t0 else "", "t0_mono_s": t0,
                    "fc_dump": name_d, "acc_lpf_hz": fc["acc_lpf_hz"], "serial_hz": fc["serial_hz"], "csv": " ".join(have), "armed_s": armed,
                    "phases": phases, "strike": strike, "end": end})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drone", required=True, help="the folder under the flight logs root (gollum, frodo, ...)")
    ap.add_argument("--flightlogs", help="the recorded runs' root (default: local.yaml's flightlogs)")
    ap.add_argument("--fc-config", action="append", default=[],
                    help="a directory of saved dumps (<name>/dump_all.txt), searched for each run's dump by "
                         "name; repeatable; this repo's onboard/fc_config/<drone> is always searched first")
    ap.add_argument("--out", required=True, help="the CSV to write")
    a = ap.parse_args()
    dirs = [os.path.join(REPO, "onboard", "fc_config", a.drone)] + [os.path.expanduser(d) for d in a.fc_config]
    r = rows(localcfg.flightlogs(a.flightlogs), a.drone, dirs)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(r[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(r)
    print("manifest: %d runs of %s, %d boots -> %s" % (len(r), a.drone, 1 + max(int(x["boot"]) for x in r if x["boot"] != ""), a.out))


if __name__ == "__main__":
    main()
