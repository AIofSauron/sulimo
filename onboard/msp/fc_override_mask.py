#!/usr/bin/env python3
"""Make the FC's MSP override mask what the sequence expects, and leave the dump its
preflight checks against.

    ./fc_override_mask.py 15                       # the pad modes: all four sticks
    ./fc_override_mask.py 15 --date 2026-09-18     # name the folder by the laptop's date (no RTC here)
    ./fc_override_mask.py 4 --why throttle_only    # the old mode 1: the pilot keeps roll, pitch, yaw

`start_sequence.py --mask-check dump` (the default) never asks the FC: it reads the dump
`fc_config/<drone>/<date>_<n>_<why>/dump_all.txt` that is NAMED (--fc-dump, a run yaml's
`fc_dump:`; the drone's only dump when there is just one -- never
"the newest by folder name") and compares its `msp_override_channels_mask` with
`--override-mask`. So the FC and that file have to agree, and both have to say what the
command wants. This does the three steps
that were being done by hand (2026-09-18: a folder made for the mask-15 dump but left
empty kept the check on the previous day's mask-4 dump, and every run of the morning
ended `not ready: ['override mask and switches']` with the FC itself already on 15):

  1. read the live mask over the CLI;
  2. if it differs from MASK: `set msp_override_channels_mask = MASK`, `save` (the FC
     reboots), then read it back;
  3. dump the whole configuration (fc_backup.backup) into
     `~/target/fc_config/<drone>/<date>_<n>_mask<MASK>[_<why>]/`, n the next free index
     that day, run the sequence's own check on it, and say how to name it.

One FC reboot when the mask was already right, two when it had to be set. Nothing else
may hold the port (a running start_sequence.py or logger is refused), the FC has to be
disarmed: battery in, props off. `--drone`, else the AIGP_DRONE parameter, else `~/.drone_name` names the drone. Exit 0 only when the
check passes on the new dump.
"""
from __future__ import annotations

import argparse
import datetime
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, TARGET)

import fc_backup  # noqa: E402
import fc_cli  # noqa: E402

SETTING = "msp_override_channels_mask"
PORT_HOLDERS = "start_sequence|sysid_logger|baro_hover|msp_bench|override_check|accel_calibrate|live_pnp|fc_backup|fc_cli"
FOLDER_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:_(\d+))?(?:_|$)")


def others_on_port(pattern=PORT_HOLDERS):
    """Command lines of other processes that could hold the MSP port (pgrep -af)."""
    try:
        out = subprocess.run(["pgrep", "-af", pattern], capture_output=True, text=True, check=False).stdout
    except OSError:
        return []
    me = str(os.getpid())
    return [ln for ln in out.splitlines() if ln.split(" ", 1)[0] != me and "pgrep" not in ln]


def dumps_in(config_dir):
    """every <folder>/dump_all.txt in this drone's fc_config folder, sorted by folder name"""
    import glob
    return sorted(glob.glob(os.path.join(config_dir, "*", "dump_all.txt")))


def next_folder(config_dir, date, mask, why=""):
    """`<date>_<n>_mask<mask>[_<why>]`, n one past the highest index already used on that date."""
    n = 0
    if os.path.isdir(config_dir):
        for name in os.listdir(config_dir):
            m = FOLDER_RE.match(name)
            if m and m.group(1) == date and m.group(2):
                n = max(n, int(m.group(2)))
    return f"{date}_{n + 1}_mask{mask}" + (f"_{why}" if why else "")


def main(argv=None, echo=print):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mask", type=int, help="the msp_override_channels_mask wanted (15: all four sticks; 4: throttle only)")
    ap.add_argument("--port", default="/dev/ttyTHS1")
    ap.add_argument("--baud", type=int, default=460800)
    ap.add_argument("--date", default=None, help="folder date (default: the board's clock, which may be stale)")
    ap.add_argument("--why", default="", help="suffix on the folder name, e.g. all_sticks")
    ap.add_argument("--drone", default=None, help="default: the AIGP_DRONE parameter, else ~/.drone_name; neither is an error")
    ap.add_argument("--fc-config", default=os.path.join(TARGET, "fc_config"),
                    help="where the sequence looks: fc_config/<drone>/ beside start_sequence.py")
    a = ap.parse_args(argv)

    from seqlib import link as seq        # the check itself, so this and PREFLIGHT cannot disagree
    sys.path.insert(0, os.path.join(os.path.dirname(TARGET), "flight_client"))
    import drone_identity
    try:
        drone, _ = drone_identity.resolve(a.drone, who="fc_override_mask")      # --drone, else AIGP_DRONE, else ~/.drone_name
    except drone_identity.DroneNotNamed as e:
        ap.error(str(e))
    busy = others_on_port()
    if busy:
        raise fc_cli.CliError("something else holds the MSP port; stop it first:\n  " + "\n  ".join(busy))
    date = a.date or f"{datetime.date.today():%Y-%m-%d}"
    config_dir = os.path.join(os.path.expanduser(a.fc_config), drone)
    folder = next_folder(config_dir, date, a.mask, re.sub(r"[^A-Za-z0-9]+", "_", a.why).strip("_"))
    out_dir = os.path.join(config_dir, folder)

    echo(f"FC on {a.port}: reading {SETTING} (the FC reboots on leaving the CLI)")
    with fc_cli.BetaflightCli(a.port, a.baud, timeout_s=60.0) as cli:
        if cli.status_armed():
            raise fc_cli.CliError("the FC reports armed: disarm first")
        live = int(cli.get(SETTING))
        if live == a.mask:
            echo(f"  {SETTING} = {live}: already what is wanted; dumping into {out_dir}")
            fc_backup.backup(a.port, a.baud, out_dir, echo, cli=cli)
        else:
            echo(f"  {SETTING} = {live}, wanted {a.mask}: set + save")
            cli.set(SETTING, a.mask)
            cli.save()
    fc_cli.wait_for_msp(a.port, a.baud)
    if live != a.mask:
        echo(f"FC back on MSP after the save; dumping into {out_dir}")
        fc_backup.backup(a.port, a.baud, out_dir, echo)

    dump_path = os.path.join(out_dir, "dump_all.txt")
    mask, aux_text = seq.read_dump_config(dump_path)
    if mask != a.mask:
        raise fc_cli.CliError(f"the dump says {SETTING} = {mask}, wanted {a.mask}: the save did not take")
    ok, detail = seq.check_override_config(mask, seq.parse_aux(aux_text), a.mask)
    echo(f"{'PASS' if ok else 'FAIL'} override mask and switches: {detail}")
    echo(f"  dump: {dump_path}")
    found = dumps_in(config_dir)
    echo(f"  {'set and ' if live != a.mask else ''}dumped. The sequence reads a dump only when it is named (--fc-dump, a run yaml's "
         f"fc_dump: {os.path.basename(os.path.dirname(dump_path))}); a drone's only dump is picked by itself, "
         f"with {len(found)} here it is refused until one is named")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except fc_cli.CliError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
