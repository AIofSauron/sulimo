#!/usr/bin/env python3
"""Back up the flight controller's whole configuration over the CLI.

    ./fc_backup.py                       # -> ~/flightlogs/NNNN_fc_backup/
    ./fc_backup.py --out DIR

Writes `version.txt`, `status.txt`, `get_acc_calibration.txt`, `diff_all.txt` (what
differs from the firmware defaults; paste it into the Betaflight CLI to restore, it
ends with `save`) and `dump_all.txt` (every setting). The FC reboots when the CLI is
left (~3 s). Nothing else may hold the MSP port meanwhile.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import fc_cli  # noqa: E402
import run_dirs  # noqa: E402

COMMANDS = ("version", "status", "get acc_calibration", "diff all", "dump all")


def backup(port, baud, out_dir, echo=print, cli=None):
    """Write the five files into `out_dir`. With `cli` (an open BetaflightCli, opened
    with timeout_s >= 60: `dump all` is ~50 KB at 115200) the dump goes through that
    session and the caller leaves it and waits for MSP; otherwise this opens its own
    session (one FC reboot) and waits."""
    os.makedirs(out_dir, exist_ok=True)
    written = {}

    def dump(cli):
        for cmd in COMMANDS:
            out = cli.command(cmd)
            name = cmd.replace(" ", "_") + ".txt"
            with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
                fh.write(out + "\n")
            written[name] = len(out.splitlines())
            echo(f"  {name}: {written[name]} lines")

    if cli is not None:
        dump(cli)
    else:
        with fc_cli.BetaflightCli(port, baud, timeout_s=60.0) as cli:
            dump(cli)
        fc_cli.wait_for_msp(port, baud)
    if written.get("dump_all.txt", 0) < 500 or written.get("diff_all.txt", 0) < 5:
        raise fc_cli.CliError("dump looks truncated; run again with nothing else on the port")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyTHS1")
    ap.add_argument("--baud", type=int, default=460800)
    ap.add_argument("--out", help="directory to write (default ~/flightlogs/NNNN_fc_backup)")
    a = ap.parse_args(argv)
    out_dir = a.out or run_dirs.make_run_dir("~/flightlogs", "fc_backup")
    print(f"backing up the FC configuration to {out_dir}")
    backup(a.port, a.baud, out_dir)
    print("FC back on MSP. To restore: open the Betaflight CLI and paste diff_all.txt (it ends with save).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
