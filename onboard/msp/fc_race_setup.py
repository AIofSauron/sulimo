#!/usr/bin/env python3
"""Check or flash the canonical fleet Betaflight racing settings on any drone, and audit saved FC dumps.

On a drone (battery in, props off, nothing else holding the MSP port):
    python3 ~/target/msp/fc_race_setup.py --check
    python3 ~/target/msp/fc_race_setup.py --apply --date 2026-12-09

On the laptop (no FC connected -- audits committed dumps under onboard/fc_config/):
    python3 onboard/msp/fc_race_setup.py --check-fleet
    python3 onboard/msp/fc_race_setup.py --check-dump onboard/fc_config/gimli/2026-12-10_1_race_am_off/dump_all.txt

Applies ONLY the canonical racing settings that differ (never touches per-drone
`acc_calibration`, motor directions, or `rc_smoothing`), runs `save`, waits for MSP,
dumps the full configuration into `~/target/fc_config/<drone>/<date>_<n>_race_setup/`,
and verifies the saved `dump_all.txt`.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, TARGET)

import fc_backup  # noqa: E402
import fc_cli  # noqa: E402
import fc_override_mask as fom  # noqa: E402

# Canonical fleet racing settings (master / global Betaflight settings):
#   msp_override_channels_mask = 15   -- all four sticks (AETR) under Jetson MSP override
#   runaway_takeoff_prevention = OFF  -- prevents mid-air anti-taz disarm out of autonomous hover (Gimli 0068_auto)
#   acc_lpf_hz                 = 25   -- validated 25 Hz vibration/latency sweet spot (Gimli hover FFT)
GLOBAL_SETTINGS = (
    ("msp_override_channels_mask", 15),
    ("runaway_takeoff_prevention", "OFF"),
    ("acc_lpf_hz", 25),
)

# Canonical rateprofile 0 settings (1000 deg/s linear Betaflight rates: 200 * 0.55 / (1 - 0.89) = 1000 deg/s):
RATEPROFILE_INDEX = 0
RATE_SETTINGS = (
    ("rates_type", "BETAFLIGHT"),
    ("roll_rc_rate", 55),
    ("pitch_rc_rate", 55),
    ("yaw_rc_rate", 55),
    ("roll_expo", 0),
    ("pitch_expo", 0),
    ("yaw_expo", 0),
    ("roll_srate", 89),
    ("pitch_srate", 89),
    ("yaw_srate", 89),
)

# Informational settings reported (never modified by --apply):
INFO_SETTINGS = (
    "rc_smoothing",
    "rc_smoothing_throttle_cutoff",
    "rc_smoothing_setpoint_cutoff",
    "rc_smoothing_feedforward_cutoff",
)

FOLDER_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:_(\d+))?(?:_|$)")


def _norm(val):
    if isinstance(val, int):
        return str(val)
    return str(val).strip().upper()


def _parse_section_settings(text, section_header=None):
    """Extract `set key = value` from either the master section (section_header=None) or a named block like `rateprofile 0`."""
    out = {}
    in_section = section_header is None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if re.match(r"^(profile|rateprofile)\s+\d+$", line):
            if section_header is None:
                in_section = False
            else:
                in_section = (line == section_header)
            continue
        if not in_section:
            continue
        m = re.match(r"^set\s+([a-z0-9_]+)\s*=\s*(.+?)\s*$", line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def check_dump_text(text):
    """Audit a `dump all` text against GLOBAL_SETTINGS, RATE_SETTINGS (rateprofile 0), override switches, and always-on ANGLE.

    Returns dict(ok=bool, failures=[str], global_vals=dict, rate_vals=dict, info_vals=dict).
    """
    from seqlib import link as seq

    glob_map = _parse_section_settings(text, None)
    rate_map = _parse_section_settings(text, f"rateprofile {RATEPROFILE_INDEX}")
    failures = []

    for key, want in GLOBAL_SETTINGS:
        got = glob_map.get(key)
        if got is None:
            failures.append(f"{key}: missing (want {want})")
        elif _norm(got) != _norm(want):
            failures.append(f"{key} = {got} (want {want})")

    for key, want in RATE_SETTINGS:
        got = rate_map.get(key)
        if got is None:
            failures.append(f"rateprofile {RATEPROFILE_INDEX} {key}: missing (want {want})")
        elif _norm(got) != _norm(want):
            failures.append(f"rateprofile {RATEPROFILE_INDEX} {key} = {got} (want {want})")

    # Check override mask & switches + no always-on ANGLE on RATE drones
    mask_str = glob_map.get("msp_override_channels_mask")
    mask = int(mask_str) if (mask_str and mask_str.isdigit()) else None
    ok_ovr, detail_ovr = seq.check_override_config(mask, seq.parse_aux(text), 15)
    if not ok_ovr:
        failures.append(f"override switches: {detail_ovr}")
    angle_on = re.findall(r"^aux \d+ 1 \d+ 900 2100 .*$", text, re.M)
    if angle_on:
        failures.append(f"always-on ANGLE present ({angle_on[0]})")

    info_vals = {k: glob_map.get(k, "<unset>") for k in INFO_SETTINGS}
    return dict(ok=not failures, failures=failures, global_vals=glob_map, rate_vals=rate_map, info_vals=info_vals)


def check_dump_file(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return check_dump_text(fh.read())


def next_race_folder(config_dir, date, why="race_setup"):
    n = 0
    if os.path.isdir(config_dir):
        for name in os.listdir(config_dir):
            m = FOLDER_RE.match(name)
            if m and m.group(1) == date and m.group(2):
                n = max(n, int(m.group(2)))
    return f"{date}_{n + 1}_{why}"


def check_fleet(fc_config_dir, echo=print):
    """Audit every drone folder under `fc_config_dir` (e.g. onboard/fc_config) and any drone listed in autonomy.yaml."""
    seen = set()
    if os.path.isdir(fc_config_dir):
        seen.update(
            d for d in os.listdir(fc_config_dir)
            if os.path.isdir(os.path.join(fc_config_dir, d)) and not d.startswith(".")
        )
    autonomy_path = os.path.join(os.path.dirname(fc_config_dir), "autonomy.yaml")
    if os.path.isfile(autonomy_path):
        try:
            import yaml
            cfg = yaml.safe_load(open(autonomy_path, encoding="utf-8")) or {}
            seen.update(str(k) for k in (cfg.get("drones") or {}).keys())
        except Exception:
            pass
    drones = sorted(seen)
    all_ok = True
    if not drones:
        echo(f"FAIL: no drone folders found under {fc_config_dir}")
        return False
    for drone in drones:
        dumps = sorted(glob.glob(os.path.join(fc_config_dir, drone, "*", "dump_all.txt")))
        if not dumps:
            echo(f"FAIL  {drone:8s}  no dump_all.txt in {os.path.join(fc_config_dir, drone)}")
            all_ok = False
            continue
        if len(dumps) > 1:
            echo(f"WARN  {drone:8s}  {len(dumps)} dumps present; checking newest: {os.path.basename(os.path.dirname(dumps[-1]))}")
        dump = dumps[-1]
        res = check_dump_file(dump)
        folder = os.path.basename(os.path.dirname(dump))
        info = " ".join(f"{k.replace('rc_smoothing_', 'rcs_')}={v}" for k, v in res["info_vals"].items())
        if res["ok"]:
            echo(f"PASS  {drone:8s}  ({folder})  [{info}]")
        else:
            all_ok = False
            echo(f"FAIL  {drone:8s}  ({folder})  [{info}]")
            for f in res["failures"]:
                echo(f"        - {f}")
    return all_ok


def run_live(args, echo=print):
    sys.path.insert(0, os.path.join(os.path.dirname(TARGET), "flight_client"))
    import drone_identity
    try:
        drone, _ = drone_identity.resolve(args.drone, who="fc_race_setup")
    except drone_identity.DroneNotNamed as e:
        raise fc_cli.CliError(str(e))
    busy = fom.others_on_port()
    if busy:
        raise fc_cli.CliError("something else holds the MSP port; stop it first:\n  " + "\n  ".join(busy))

    date = args.date or f"{datetime.date.today():%Y-%m-%d}"
    config_dir = os.path.join(os.path.expanduser(args.fc_config), drone)
    folder = next_race_folder(config_dir, date, re.sub(r"[^A-Za-z0-9]+", "_", args.why).strip("_") or "race_setup")
    out_dir = os.path.join(config_dir, folder)

    changes = []
    echo(f"FC on {args.port} ({drone}): reading canonical race settings (FC reboots when leaving CLI)")
    with fc_cli.BetaflightCli(args.port, args.baud, timeout_s=60.0) as cli:
        if cli.status_armed():
            raise fc_cli.CliError("the FC reports armed: disarm first")
        for key, want in GLOBAL_SETTINGS:
            got = cli.get(key)
            if _norm(got) != _norm(want):
                changes.append(("global", key, got, want))
                echo(f"  DIFF  {key} = {got}  (want {want})")
            else:
                echo(f"  OK    {key} = {got}")

        cli.command(f"rateprofile {RATEPROFILE_INDEX}")
        for key, want in RATE_SETTINGS:
            got = cli.get(key)
            if _norm(got) != _norm(want):
                changes.append(("rate", key, got, want))
                echo(f"  DIFF  rateprofile {RATEPROFILE_INDEX} {key} = {got}  (want {want})")
            else:
                echo(f"  OK    rateprofile {RATEPROFILE_INDEX} {key} = {got}")

        for key in INFO_SETTINGS:
            try:
                echo(f"  INFO  {key} = {cli.get(key)}")
            except fc_cli.CliError:
                pass

        if args.apply and changes:
            echo(f"Applying {len(changes)} change(s) + save ...")
            for scope, key, _, want in changes:
                if scope == "global":
                    cli.set(key, want)
            if any(scope == "rate" for scope, *_ in changes):
                cli.command(f"rateprofile {RATEPROFILE_INDEX}")
                for scope, key, _, want in changes:
                    if scope == "rate":
                        cli.set(key, want)
            cli.save()
        elif args.apply and not changes:
            echo(f"All canonical race settings already match; dumping backup into {out_dir}")
            fc_backup.backup(args.port, args.baud, out_dir, echo, cli=cli)

    fc_cli.wait_for_msp(args.port, args.baud)

    if not args.apply:
        if changes:
            echo(f"FAIL: {len(changes)} setting(s) differ; re-run with --apply to flash and back up.")
            return 1
        echo("PASS: all live canonical race settings match.")
        return 0

    if changes:
        echo(f"FC back on MSP after save; dumping backup into {out_dir}")
        fc_backup.backup(args.port, args.baud, out_dir, echo)

    dump_path = os.path.join(out_dir, "dump_all.txt")
    res = check_dump_file(dump_path)
    if res["ok"]:
        echo(f"PASS: verified {dump_path}")
        echo(f"  Next: pull this dump back into the repo (onboard/fc_config/{drone}/{folder}/) and remove older dumps in that folder.")
        return 0
    echo(f"FAIL: post-flash verification of {dump_path} reported:")
    for f in res["failures"]:
        echo(f"  - {f}")
    return 1


def main(argv=None, echo=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="read live FC settings and verify against canonical race config (no writes)")
    mode.add_argument("--apply", action="store_true", help="flash differing canonical race settings, save, dump backup, and verify")
    mode.add_argument("--check-dump", metavar="DUMP_ALL.TXT", help="offline audit of one saved dump_all.txt")
    mode.add_argument("--check-fleet", action="store_true", help="offline audit of every drone under --fc-config")
    ap.add_argument("--port", default="/dev/ttyTHS1")
    ap.add_argument("--baud", type=int, default=460800)
    ap.add_argument("--date", default=None, help="backup folder date YYYY-MM-DD (default: board clock)")
    ap.add_argument("--why", default="race_setup", help="backup folder suffix (default: %(default)s)")
    ap.add_argument("--drone", default=None, help="drone name (default: AIGP_DRONE parameter, else ~/.drone_name)")
    ap.add_argument("--fc-config", default=os.path.join(TARGET, "fc_config"), help="fc_config directory (default: %(default)s)")
    a = ap.parse_args(argv)

    if a.check_dump:
        res = check_dump_file(a.check_dump)
        info = " ".join(f"{k.replace('rc_smoothing_', 'rcs_')}={v}" for k, v in res["info_vals"].items())
        if res["ok"]:
            echo(f"PASS  {a.check_dump}  [{info}]")
            return 0
        echo(f"FAIL  {a.check_dump}  [{info}]")
        for f in res["failures"]:
            echo(f"  - {f}")
        return 1

    if a.check_fleet:
        return 0 if check_fleet(os.path.expanduser(a.fc_config), echo=echo) else 1

    return run_live(a, echo=echo)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except fc_cli.CliError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
