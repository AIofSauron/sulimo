#!/usr/bin/env python3
"""./cal DRONE -- walk one drone through its calibrations from the laptop, archiving what
is live first. Settings: calibration/cal.yaml. Docs: docs/runbooks/calibrate-a-drone.md.

    ./cal frodo                       every step, each one announced and skippable
    ./cal gollum --wifi               over Wi-Fi (ssh gollum-wifi); --host ALIAS for another
    ./cal frodo --from static         start at a step (after a power cycle, say)
    ./cal frodo --only camera,tape    just these
    ./cal frodo --list                the steps, and nothing else

The steps, in order (calibration/README.md rows in brackets):

    archive  what is live now -> calibration/DRONE/archive/<date>_before_recal/. Never
             overwrites a file already archived, so a second run the same day keeps the
             first run's "before"
    backup   [1] fc_backup.py on the board -> onboard/fc_config/DRONE/<date>_0_before_recal/
    accel    [3, 4, 5] accel_calibrate.py, six sides, WITHOUT --apply-to-fc (the FC ends as it
             was); old against new; then asks before installing the offsets on the FC and
             before changing accel_scale in onboard/autonomy.yaml
    static   [6] sysid_logger --no-camera, level and untouched, then tools/imu_calibrate.py
    camera   [8] a ChArUco recording, then calibrate_camera.py into a CANDIDATE file; old
             against new; asks before making it live, and carries the mount fields over
             (calibrate_camera.py alone drops pad_camera_height_m)
    tape     [10, 10b] pad camera height and lever arm; Enter keeps the value
    mask     [2] fc_override_mask.py with the mask the FC already has: changes nothing, and
             leaves PREFLIGHT a dump taken after the recalibration

Props OFF, battery in, FC disarmed, one drone on the cable. Every FC step reboots the FC, and
about half of those reboots leave it silent until a battery power cycle: a step that fails
offers retry, and a `save` has landed even when the reboot did not come back.

Nothing is committed and nothing is pushed to the board; the last screen says what is owed.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import localcfg  # noqa: E402
STEPS = ["archive", "backup", "accel", "static", "camera", "tape", "mask"]
MOUNT_KEYS = ["camera_tilt_deg", "pad_camera_height_m", "camera_offset_body_m"]

RED, GRN, YEL, BOLD, OFF = "\033[31m", "\033[32m", "\033[33m", "\033[1m", "\033[0m"


class Quit(Exception):
    pass


# ---------------------------------------------------------------------------------------
# The terminal
# ---------------------------------------------------------------------------------------
def say(text="", colour=""):
    print(f"{colour}{text}{OFF if colour else ''}", flush=True)


def ask(prompt, choices):
    """One key from `choices` (lower case); Enter is the first."""
    while True:
        try:
            got = input(f"{BOLD}{prompt}{OFF} ").strip().lower()
        except EOFError:
            raise Quit
        got = got[:1] or choices[0]
        if got in choices:
            return got


def yes(prompt):
    """y/N: only an explicit y is a yes."""
    return ask(f"{prompt} [y/N]", "ny") == "y"


# ---------------------------------------------------------------------------------------
# The session: what ran, for the summary file
# ---------------------------------------------------------------------------------------
class Session:
    def __init__(self, drone, host, date, cfg, flightlogs=None):
        self.drone, self.host, self.date, self.cfg = drone, host, date, cfg
        self.cal_dir = REPO / "calibration" / drone
        self.archive_dir = self.cal_dir / "archive" / f"{date}_before_recal"
        self.fc_dir = REPO / "onboard" / "fc_config" / drone
        self.logs = Path(localcfg.flightlogs(flightlogs)) / drone
        self.lines = []          # the summary's "what happened"
        self.owed = []           # the summary's "still by hand"
        self.changed = []        # repo files written

    def note(self, text):
        self.lines.append(text)

    def wrote(self, path):
        rel = Path(path).resolve().relative_to(REPO).as_posix()
        if rel not in self.changed:
            self.changed.append(rel)
        return rel


# ---------------------------------------------------------------------------------------
# The board
# ---------------------------------------------------------------------------------------
def ssh_out(s, cmd, tries=3):
    """stdout of a quiet command on the board, or None. The USB link drops about every other
    connection, so a failure is retried before it is believed."""
    for i in range(tries):
        r = subprocess.run(["ssh", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes", s.host, cmd],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout
        if r.returncode != 255:          # the command ran and failed: not the link
            return None
        time.sleep(2)
    return None


def wait_for_board(s, seconds=180):
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        if ssh_out(s, "true", tries=1) is not None:
            return True
        print(".", end="", flush=True)
        time.sleep(3)
    print()
    return False


def check_board(s):
    say(f"== the board: ssh {s.host}", GRN)
    if not wait_for_board(s, seconds=45):
        raise SystemExit(f"{RED}no answer from ssh {s.host}. Cable, or --wifi / --host (docs/getting-started/setup.md).{OFF}")
    name = (ssh_out(s, "cat ~/.drone_name 2>/dev/null") or "").strip()
    if name != s.drone:
        raise SystemExit(f"{RED}the board on the link calls itself '{name or '(nothing)'}', not '{s.drone}'. "
                         f"Nothing done: one drone's calibration must never land on another.{OFF}")
    say(f"   it is {name}")
    port_free(s)


def port_free(s):
    """One process at a time may hold the MSP port or the camera. Says who does; asks."""
    while True:
        busy = (ssh_out(s, "pgrep -af 'start_sequence|sysid_logger|baro_hover|msp_bench|accel_calibrate|live_pnp|"
                           "show-camera|live-view|gst-launch|nvarguscamerasrc' | grep -v pgrep") or "").strip()
        service = (ssh_out(s, "systemctl is-active sysid-logger 2>/dev/null") or "").strip()
        if not busy and service != "active":
            return
        say("   something on the board holds the MSP port or the camera:", YEL)
        for ln in busy.splitlines():
            say(f"     {ln}")
        if service == "active":
            say("     the boot logger (sysid-logger.service) is active")
            if yes("   stop it now (sudo ~/target/autolog.sh stop; asks the board's password)?"):
                subprocess.call(["ssh", "-t", s.host, "sudo ~/target/autolog.sh stop"])
                s.owed.append(f"the boot logger was stopped on {s.drone}: `ssh {s.host} sudo ~/target/autolog.sh start` "
                              "if it should run again")
                continue
        k = ask("   [r]echeck / [c]ontinue anyway / [q]uit", "rcq")
        if k == "q":
            raise Quit
        if k == "c":
            return


def runs_on_board(s):
    out = ssh_out(s, "ls -1 ~/flightlogs 2>/dev/null")
    return set(out.split()) if out is not None else set()


def board_step(s, cmd, what, suffix=None):
    """Run `cmd` on the board with this terminal attached (its prompts are yours). Returns
    the new run directory's name when `suffix` is given, True otherwise, None if skipped."""
    while True:
        before = runs_on_board(s) if suffix else set()
        say(f"   $ ssh -t {s.host} {cmd}", YEL)
        proc = subprocess.Popen(["ssh", "-t", s.host, cmd])
        while True:
            try:
                rc = proc.wait()
                break
            except KeyboardInterrupt:
                # Ctrl-C went to the board's script too, which cleans up after itself (the
                # accelerometer session puts the FC's zero back). Wait for it; never orphan it.
                say("\n   (Ctrl-C passed to the board; waiting for it to finish)", YEL)
        new = sorted(r for r in runs_on_board(s) - before if r.endswith(suffix)) if suffix else []
        if rc == 0 and (not suffix or new):
            return new[-1] if suffix else True
        say(f"   {what} did not finish (exit {rc}).", RED)
        say("   If the FC went silent after a CLI reboot (about one in two): power-cycle the battery,\n"
            "   wait for the board to boot, then retry. A `save` has landed either way.")
        if suffix and new:
            say(f"   it left a run all the same: {new[-1]}")
        k = ask("   [r]etry / [s]kip this step / [q]uit" + (" / [u]se the run it left" if suffix and new else ""),
                "rsq" + ("u" if suffix and new else ""))
        if k == "q":
            raise Quit
        if k == "s":
            return None
        if k == "u":
            return new[-1]
        say("   waiting for the board", YEL)
        wait_for_board(s)
        port_free(s)


def fetch_run(s, run, video=False):
    """One run directory, board -> laptop logs, checked file by file against the board's
    sizes (a half-copied run looks like a run). Exports its CSVs."""
    s.logs.mkdir(parents=True, exist_ok=True)
    exclude = "" if video else " --exclude camera.mkv"
    say(f"   fetching {run}{'' if video else ' (without any video)'} -> {s.logs / run}")
    for attempt in range(3):
        src = subprocess.Popen(["ssh", s.host, f"tar -C ~/flightlogs{exclude} -cf - {run}"], stdout=subprocess.PIPE)
        dst = subprocess.Popen(["tar", "-xf", "-"], stdin=src.stdout, cwd=str(s.logs))
        src.stdout.close()
        dst.wait(), src.wait()
        listing = ssh_out(s, f"cd ~/flightlogs && find {run} -type f -printf '%s %p\\n'") or ""
        bad = []
        for ln in listing.splitlines():
            size, path = ln.split(" ", 1)
            if not video and path.endswith("camera.mkv"):
                continue
            local = s.logs / path
            if not local.is_file() or local.stat().st_size != int(size):
                bad.append(path)
        if listing and not bad and src.returncode == 0:
            break
        say(f"   incomplete ({len(bad)} file(s) short or missing); again", YEL)
    else:
        raise SystemExit(f"{RED}could not fetch {run} whole after three tries. It is safe on the board.{OFF}")
    log = s.logs / run / "flight.aigplog"
    if log.is_file() and not (s.logs / run / "csv").is_dir():
        subprocess.run([sys.executable, str(REPO / "onboard" / "export_aigplog.py"), str(log)],
                       stdout=subprocess.DEVNULL)
    return s.logs / run


def laptop_python(s, test):
    """The configured laptop python if `test` (a -c program) runs in it, else the one ./cal runs under if it does, else None."""
    for cmd in ([str(c) for c in s.cfg["laptop_python"]], [sys.executable]):
        cmd[0] = shutil.which(cmd[0]) or cmd[0]
        try:
            if subprocess.run(cmd + ["-c", test], capture_output=True, timeout=120).returncode == 0:
                return cmd
        except (OSError, subprocess.TimeoutExpired):
            pass
    return None


# ---------------------------------------------------------------------------------------
# Small readers and writers. utf-8 and newline="" everywhere: this checkout has CRLF files,
# and on Windows a default-encoding write truncates the file when it meets an arrow.
# ---------------------------------------------------------------------------------------
def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path, data, indent):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=indent)
        fh.write("\n")


def newest(folder, pattern, exclude=()):
    found = sorted(p for p in Path(folder).glob(pattern) if p.name not in exclude)
    return found[-1] if found else None


def dump_setting(dump_text, name):
    m = re.search(rf"^set {re.escape(name)} = (.+?)\s*$", dump_text, re.M)
    return m.group(1) if m else None


def fmt3(v, spec):
    return "  ".join(format(x, spec) for x in v)


# ---------------------------------------------------------------------------------------
# archive
# ---------------------------------------------------------------------------------------
def step_archive(s):
    a = s.archive_dir
    a.mkdir(parents=True, exist_ok=True)
    kept = []

    def keep(src, name):
        dst = a / name
        if Path(src).is_file() and not dst.exists():       # never overwrite an archived "before"
            shutil.copy2(src, dst)
        if dst.exists():
            kept.append(name)

    keep(s.cal_dir / "camera_intrinsics.json", "camera_intrinsics.json")
    keep(s.cal_dir / "README.md", "README_as_it_was.md")
    entry = a / "autonomy_entry.yaml"
    if not entry.exists():
        with open(REPO / "onboard" / "autonomy.yaml", encoding="utf-8") as fh:
            drones = (yaml.safe_load(fh) or {}).get("drones", {})
        with open(entry, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f"# onboard/autonomy.yaml, drones.{s.drone}, as it was on {s.date} before ./cal\n")
            yaml.safe_dump({s.drone: drones.get(s.drone, {})}, fh, sort_keys=False)
    kept.append("autonomy_entry.yaml")
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    readme = a / "README.md"
    if not readme.exists():
        with open(readme, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f"# {s.drone}: what was live before the {s.date} recalibration\n\n"
                     f"Written by `./cal {s.drone}` at commit `{head}`, before anything was measured.\n\n"
                     "| file | what |\n|---|---|\n"
                     "| `camera_intrinsics.json` | the live camera file: intrinsics, `camera_tilt_deg`, "
                     "`pad_camera_height_m`, `camera_offset_body_m` |\n"
                     "| `autonomy_entry.yaml` | this drone's entry in `onboard/autonomy.yaml` (accel scale, "
                     "sigma_wb0, hover throttle) |\n"
                     "| `README_as_it_was.md` | the drone's calibration README |\n"
                     "| `fc_dump_all.txt`, `fc_diff_all.txt` | the FC as it was, `acc_calibration` included "
                     "(the `backup` step) |\n\n"
                     "The dated accelerometer and IMU JSONs next to this folder are not copied: a new session "
                     "writes new dated files and never touches them.\n\n"
                     "**To go back:** copy `camera_intrinsics.json` up one level; put `autonomy_entry.yaml`'s "
                     "values back in `onboard/autonomy.yaml`; for the FC's accelerometer zero, in the Betaflight "
                     "CLI `set acc_calibration = <the value in fc_dump_all.txt>` then `save`, or paste all of "
                     "`fc_diff_all.txt`. Then `./sync-drone.sh " + s.drone + " push`.\n")
    s.wrote(a / "README.md")
    say(f"   archived in {a.relative_to(REPO).as_posix()}/: {', '.join(kept)}")
    s.note(f"archive: `{a.relative_to(REPO).as_posix()}/` ({', '.join(kept)})")


# ---------------------------------------------------------------------------------------
# backup
# ---------------------------------------------------------------------------------------
def step_backup(s):
    say("   Battery in, props OFF, disarmed. The FC reboots once.")
    run = board_step(s, "python3 -u ~/target/msp/fc_backup.py", "the FC backup", suffix="_fc_backup")
    if not run:
        return s.note("backup: skipped")
    got = fetch_run(s, run)
    dst = s.archive_dir                  # never onboard/fc_config/: with a second dump there, a run that names none is refused
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("dump_all.txt", "diff_all.txt"):
        if (got / name).is_file() and not (dst / f"fc_{name}").exists():       # never overwrite an archived "before"
            shutil.copy2(got / name, dst / f"fc_{name}")
            s.wrote(dst / f"fc_{name}")
    dump = (got / "dump_all.txt").read_text(encoding="utf-8", errors="replace") if (got / "dump_all.txt").is_file() else ""
    zero = dump_setting(dump, "acc_calibration")
    say(f"   FC backup {run} -> {dst.relative_to(REPO).as_posix()}/   acc_calibration = {zero}")
    s.note(f"backup: run `{run}` -> `{dst.relative_to(REPO).as_posix()}/`; the FC's `acc_calibration` was `{zero}`")


# ---------------------------------------------------------------------------------------
# accel
# ---------------------------------------------------------------------------------------
def step_accel(s):
    e = s.cfg["expect"]
    say("   Six sides, PX4 style. Have blocks or a box ready for nose-down, tail-down and the two\n"
        "   sides. Put the drone on any side not yet done, let go, wait for the script to say\n"
        "   rotate. FC powered 5-10 min first. Ctrl-C fits what was measured and restores the FC.\n"
        "   The FC reboots two or three times (its zero is cleared for the measurement, then put back).")
    cmd = (f"python3 -u ~/target/accel_calibrate.py --samples {int(s.cfg['accel_samples'])}"
           + (" --lenient" if s.cfg.get("accel_lenient") else ""))
    run = board_step(s, cmd, "the six-side session", suffix="_accel_cal")
    if not run:
        return s.note("accel: skipped")
    got = fetch_run(s, run)
    if not (got / "accel_calibration.json").is_file():
        say("   the session wrote no accel_calibration.json (no side completed?)", RED)
        return s.note(f"accel: run `{run}` produced no fit")
    new_path = s.cal_dir / f"{s.date}_accel_six_side.json"
    old_path = newest(s.cal_dir, "*_accel_six_side.json", exclude=(new_path.name,))
    shutil.copy2(got / "accel_calibration.json", new_path)
    s.wrote(new_path)
    new = read_json(new_path)["fit"]
    sides = read_json(new_path).get("sides", {})
    fc = new.get("fc_acc_calibration") or {}

    say(f"\n   {'':22}{'offset, m/s^2':^30}{'scale':^30}")
    if old_path:
        old = read_json(old_path)["fit"]
        say(f"   {old_path.name[:10] + ' (was)':22}{fmt3(old['offset_mss'], '+8.4f'):^30}{fmt3(old['scale'], '8.5f'):^30}")
    say(f"   {s.date + ' (now)':22}{fmt3(new['offset_mss'], '+8.4f'):^30}{fmt3(new['scale'], '8.5f'):^30}")
    if old_path:
        say(f"   {'change':22}{fmt3([n - o for n, o in zip(new['offset_mss'], old['offset_mss'])], '+8.4f'):^30}"
            f"{fmt3([n - o for n, o in zip(new['scale'], old['scale'])], '+8.5f'):^30}")
    warnings = []
    if len(sides) < 6:
        warnings.append(f"only {len(sides)} of 6 sides measured: {', '.join(sides)}")
    if any(v is None for v in new["offset_counts"]):
        warnings.append("an axis has no offset (its two sides were not both measured)")
    else:
        if max(abs(v) for v in new["offset_mss"]) > e["accel_offset_max_mss"]:
            warnings.append(f"an offset is over {e['accel_offset_max_mss']} m/s^2 (every drone so far: under 0.06)")
        if max(abs(v - 1) for v in new["scale"]) > e["accel_scale_max_dev"]:
            warnings.append(f"a scale is more than {e['accel_scale_max_dev']:.0%} from 1 (every drone so far: within 0.3 %)")
    warnings += list(new.get("notes") or [])
    for w in warnings:
        say(f"   WARNING: {w}", YEL)
    s.note(f"accel: run `{run}` -> `{s.wrote(new_path)}`; offsets {new['offset_mss']} m/s^2, scale {new['scale']}"
           + (f"; against `{old_path.name}`" if old_path else "") + (f"; WARNINGS: {'; '.join(warnings)}" if warnings else ""))
    say(f"   the FC's zero: {fc.get('note') or 'not read'}")
    if any(v is None for v in new["offset_counts"]):
        return say("   nothing to install from an incomplete fit.", YEL)

    # -- install on the FC?
    ratio = float(s.cfg["fc_raw_units_per_msp_count"])
    ours = [int(round(c * ratio)) for c in new["offset_counts"]] + [1]
    say(f"\n   FC acc_calibration now {fc.get('after')}   from this session {ours}   "
        f"(offset counts x {ratio:g} raw units per count)")
    if fc.get("after") == ours:
        say("   the same: nothing to install.", GRN)
        s.note(f"accel install: not needed, the FC already holds `{ours}`")
    elif yes(f"   install {ours} on the FC (set, save; the FC reboots twice)?"):
        install_acc_zero(s, ours, ratio, new, run, fc.get("after"))
    else:
        s.note(f"accel install: declined; the FC keeps `{fc.get('after')}`, the session proposed `{ours}`")

    # -- the estimator's scale
    set_accel_scale(s, accel_gain(new["scale"]))


def read_acc_zero(s):
    out = ssh_out(s, f"python3 ~/target/msp/fc_cli.py acc_calibration --port {s.cfg['fc_port']} --baud {s.cfg['fc_baud']}")
    m = re.search(r"acc_calibration = \[([^\]]+)\]", out or "")
    return [int(v) for v in m.group(1).split(",")] if m else None


def install_acc_zero(s, ours, ratio, fit, run, before):
    port_free(s)
    code = (f"import fc_cli; print(fc_cli.write_settings('{s.cfg['fc_port']}', {int(s.cfg['fc_baud'])}, "
            f"{{'acc_calibration': {ours}}}))")
    ok = board_step(s, f'cd ~/target/msp && python3 -u -c "{code}"', "the install")   # it reads back after the save
    back = ours if ok else None
    if not ok:
        say("   reading the FC's value back (one more reboot)...")
        back = read_acc_zero(s)
    if back != ours:
        say(f"   the FC reads back {back}, wanted {ours}. NOT installed; by hand in the Betaflight CLI:\n"
            f"     set acc_calibration = {','.join(map(str, ours))}\n     save", RED)
        s.owed.append(f"the FC's acc_calibration reads `{back}`, wanted `{ours}`: install by hand, then `./cal {s.drone} --only mask`")
        return s.note(f"accel install: FAILED, reads back `{back}`")
    path = s.cal_dir / f"{s.date}_accel_fc_install.json"
    write_json(path, {
        "date": s.date, "drone": s.drone, "tool": "./cal (tools/calibrate_drone.py), fc_cli.write_settings",
        "session": run, "raw_units_per_count": ratio,
        "raw_units_per_count_note": "from calibration/cal.yaml, not probed in this session",
        "offset_counts": fit["offset_counts"], "before": before, "installed": ours, "read_back": back,
        "eskf15_accel_scale_candidate": accel_gain(fit["scale"]), "gyro_offset_dps": fit.get("gyro_offset_dps"),
    }, indent=2)
    say(f"   installed and read back: {back}", GRN)
    s.note(f"accel install: `{before}` -> `{ours}`, read back; `{s.wrote(path)}`. The static run's |a| is its check")


def accel_gain(scale):
    """The estimator's accel_scale, true / measured (it multiplies each sample by it), from the fit's scale, measured / true."""
    return [round(1.0 / float(v), 5) for v in scale]


def set_accel_scale(s, gain):
    path = REPO / "onboard" / "autonomy.yaml"
    with open(path, encoding="utf-8", newline="") as fh:
        text = fh.read()
    live = (yaml.safe_load(text).get("drones", {}).get(s.drone, {}) or {}).get("accel_scale")
    new = list(gain)
    say(f"\n   onboard/autonomy.yaml drones.{s.drone}.accel_scale is {live}; this session says {new} (1 / the fit's scale)")
    if live is not None and [round(float(v), 5) for v in live] == new:
        return say("   the same.", GRN)
    if not yes("   write the new scale into autonomy.yaml?"):
        return s.note(f"accel scale: declined; autonomy.yaml keeps `{live}`, the session says `{new}`")
    lines = text.splitlines(keepends=True)
    start = next((i for i, ln in enumerate(lines) if re.match(rf"^  {re.escape(s.drone)}:\s*(#.*)?$", ln.rstrip("\r\n"))), None)
    at = None
    if start is not None:
        for i in range(start + 1, len(lines)):
            if re.match(r"^  \S", lines[i]) or re.match(r"^\S", lines[i]):       # the next drone, or the next section
                break
            if re.match(r"^\s+accel_scale:", lines[i]):
                at = i
                break
    eol = "\r\n" if "\r\n" in text else "\n"
    row = f"    accel_scale: [{', '.join(f'{v:.5f}' for v in new)}]   # calibration/{s.drone}/README.md, {s.date} (./cal){eol}"
    if at is not None:
        lines[at] = row
    elif start is not None:
        lines.insert(start + 1, row)
    else:                                                   # a new drone: after the last entry of drones:
        top = next(i for i, ln in enumerate(lines) if re.match(r"^drones:", ln))
        end = next((i for i in range(top + 1, len(lines)) if re.match(r"^\S", lines[i])), len(lines))
        while not lines[end - 1].strip():
            end -= 1
        lines[end:end] = [f"  {s.drone}:{eol}", row]
    out = "".join(lines)
    want = yaml.safe_load(text)
    want["drones"][s.drone] = dict(want["drones"].get(s.drone) or {}, accel_scale=new)
    if yaml.safe_load(out) != want:                         # that one value and nothing else
        say("   the edit did not read back as intended; autonomy.yaml left alone.", RED)
        return s.note("accel scale: edit refused by its own read-back")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(out)
    say("   written and read back.", GRN)
    s.note(f"accel scale: `{live}` -> `{new}` in `{s.wrote(path)}`")


# ---------------------------------------------------------------------------------------
# static
# ---------------------------------------------------------------------------------------
def step_static(s):
    dur = int(s.cfg["static_duration_s"])
    say(f"   {dur} s, level, on something rigid, nothing touching it or the table. Walk away.")
    cmd = f"python3 -u ~/target/sysid_logger.py --no-camera --duration {dur} --name static_level"
    if s.cfg.get("static_tick_hz"):
        cmd += f" --tick-hz {s.cfg['static_tick_hz']}"
    run = board_step(s, cmd, "the static log", suffix="_static_level")
    if not run:
        return s.note("static: skipped")
    got = fetch_run(s, run)

    # |a| at rest: the check on the accelerometer zero the FC now holds
    import csv
    n, sx, sy, sz = 0, 0.0, 0.0, 0.0
    imu = got / "csv" / "fc_imu.csv"
    if imu.is_file():
        with open(imu, newline="") as fh:
            for row in csv.DictReader(fh):
                sx, sy, sz, n = sx + float(row["acc_x"]), sy + float(row["acc_y"]), sz + float(row["acc_z"]), n + 1
    norm = None
    if n:
        norm = ((sx / n) ** 2 + (sy / n) ** 2 + (sz / n) ** 2) ** 0.5 / 512.0
        off = abs(norm - 1) > s.cfg["expect"]["accel_norm_tol_g"]
        say(f"   {n} IMU samples ({n / dur:.0f} Hz); mean accel ({sx / n:+.1f}, {sy / n:+.1f}, {sz / n:+.1f}) counts, "
            f"|a| = {norm:.4f} g", YEL if off else GRN)
        if off:
            say("   WARNING: |a| is off 1 g by more than the scale explains; look at the FC's acc_calibration.", YEL)

    out = s.cal_dir / f"{s.date}_imu_static_{dur}s.json"
    py = laptop_python(s, "import numpy") or [sys.executable]
    rc = subprocess.call(py + [str(REPO / "tools" / "imu_calibrate.py"), "--long", str(got), "--json", str(out)])
    if rc != 0 or not out.is_file():
        say(f"   imu_calibrate.py failed (exit {rc}); later:\n"
            f"     python tools/imu_calibrate.py --long \"{got}\" --json \"{out}\"", RED)
        s.owed.append(f"`python tools/imu_calibrate.py --long \"{got}\" --json {out.relative_to(REPO).as_posix()}`")
        return s.note(f"static: run `{run}` fetched, analysis failed")
    prev = newest(s.cal_dir, "*_imu_static_*.json", exclude=(out.name,))
    say(f"   -> {s.wrote(out)}" + (f"   (the previous one: {prev.name})" if prev else ""))
    s.note(f"static: run `{run}`, {dur} s, {n / dur:.0f} Hz" + (f", |a| {norm:.4f} g" if norm else "")
           + f" -> `{s.wrote(out)}`. Too short for bias drift: `sigma_wb0` untouched")


# ---------------------------------------------------------------------------------------
# camera
# ---------------------------------------------------------------------------------------
def intrinsics_row(d):
    k = d["camera_matrix"]
    return [k[0][0], k[1][1], k[0][2], k[1][2], d["reprojection_error"]]


def step_camera(s):
    gui_test = ("import cv2; cv2.aruco.CharucoBoard; import sys; "
                "g = [l for l in cv2.getBuildInformation().splitlines() if l.strip().startswith('GUI:')]; "
                "sys.exit(0 if g and 'NONE' not in g[0] else 1)")
    py = laptop_python(s, gui_test)
    if py is None:
        say(f"   `{' '.join(map(str, s.cfg['laptop_python']))}` needs OpenCV 4.7+ with cv2.aruco.CharucoBoard AND a\n"
            "   GUI backend (cv2.getBuildInformation()'s GUI: line must not say NONE) -- this step is live, on the\n"
            "   laptop, there is no recording to fall back on.", RED)
        return s.note("camera: skipped (no suitable OpenCV on the laptop)")
    say("   A live window opens here, streaming the drone's camera over SSH. Move the ChArUco board\n"
        "   (7x5, 36 mm, DICT_5X5_100) through many angles and distances, reaching every corner of the\n"
        "   frame, slow enough not to blur -- frames are captured automatically, the sharpest\n"
        "   kept. The on-screen status turns green once there are enough; Esc then stops and\n"
        "   calibrates. Z abandons without saving. It starts when you press Enter.")
    if ask("   [Enter] start / [s]kip", "\rs") == "s":          # "\r": Enter is the default
        return s.note("camera: skipped")
    port_free(s)
    live = s.cal_dir / "camera_intrinsics.json"
    cand = s.cal_dir / f"{s.date}_camera_intrinsics_candidate.json"
    args = [str(REPO / "tools" / "survey" / "calibrate_camera.py"), "--remote-host", s.host, "-o", str(cand),
            "--max-frames", str(s.cfg["charuco_max_frames"])]
    rc = subprocess.call(py + args)
    if rc != 0 or not cand.is_file():
        say(f"   calibrate_camera.py failed (exit {rc}) or produced nothing (too few views captured?).", RED)
        later = "python " + " ".join(f'"{a}"' if " " in a else a for a in args)
        s.owed.append(f"`{later}`")
        return s.note("camera: live capture failed or incomplete")
    s.wrote(cand)
    new = read_json(cand)
    old = read_json(live) if live.is_file() else None
    say(f"\n   {'':12}{'fx':>10}{'fy':>10}{'cx':>10}{'cy':>10}{'reproj px':>11}")
    if old:
        say(f"   {'live':12}" + "".join(f"{v:10.2f}" for v in intrinsics_row(old)[:4]) + f"{intrinsics_row(old)[4]:11.3f}")
    say(f"   {'candidate':12}" + "".join(f"{v:10.2f}" for v in intrinsics_row(new)[:4]) + f"{intrinsics_row(new)[4]:11.3f}")
    dfx = None
    if old:
        dfx = 100 * (intrinsics_row(new)[0] / intrinsics_row(old)[0] - 1)
        big = abs(dfx) > s.cfg["expect"]["focal_change_max_pct"]
        say(f"   fx changes {dfx:+.2f} %  (that is the PnP range change, in the same sense)", YEL if big else "")
        if big:
            say("   WARNING: the three cameras agreed to 0.25 %. A change this size is more likely the\n"
                "   capture (board not reaching the corners, blur, too few/too similar views) than the lens.", YEL)
    if not yes("   make the candidate the live camera_intrinsics.json (mount fields carried over)?"):
        return s.note(f"camera: -> `{cand.name}`, NOT made live" + (f" (fx {dfx:+.2f} %)" if dfx is not None else ""))
    for key in MOUNT_KEYS:                       # measured elsewhere; calibrate_camera.py -o knows none of them
        if old and key in old:
            new[key] = old[key]
    for key in (old or {}):                      # and anything else the live file carries that the tool does not write
        new.setdefault(key, old[key])
    write_json(live, new, indent=4)
    say(f"   live. Carried over: {', '.join(f'{k} = {new[k]}' for k in MOUNT_KEYS if k in new)}", GRN)
    s.note(f"camera: live capture -> `{s.wrote(live)}`" + (f", fx {dfx:+.2f} %" if dfx is not None else "")
           + f", reprojection {new['reprojection_error']:.3f} px; mount fields carried over")
    s.owed.append("the yaw plans were computed from this camera's field (`flight_client/yaw_plan.py`): regenerate "
                  "them if cx, cy or fx moved noticeably, before a `--course-yaw plan` run")


# ---------------------------------------------------------------------------------------
# tape
# ---------------------------------------------------------------------------------------
def step_tape(s):
    live = s.cal_dir / "camera_intrinsics.json"
    if not live.is_file():
        return say(f"   no {live.name} for {s.drone}: run the camera step first.", RED)
    d = read_json(live)
    lo, hi = s.cfg["expect"]["pad_camera_height_m"]
    changed = []

    def value(key, parse, bad):
        """Enter keeps what the file has; a value the file does not have yet must be given (Ctrl-C stops the session)."""
        while True:
            got = input(f"   {key} [{d.get(key)}]: ").strip()
            if not got and d.get(key) is not None:
                return
            try:
                v = parse(got)
            except ValueError:
                v = None
            if v is None:
                say(f"   {bad}" if got else f"   {s.drone} has no {key} yet: it must be measured.", YEL)
                continue
            if v != d.get(key):
                changed.append(f"{key} {d.get(key)} -> {v}")
                d[key] = v
            return

    def arm(got):
        v = [float(x) for x in got.replace(";", ",").split(",")]
        return v if len(v) == 3 and max(abs(x) for x in v) <= 0.5 else None

    def within(a, b):
        return lambda got: float(got) if a <= float(got) <= b else None

    say("   Pad camera height: the lens centre above the floor, the drone resting on the pad as it\n"
        "   will fly (its landing gear on). It scales every pad pitch measurement. Metres; Enter keeps.")
    value("pad_camera_height_m", within(lo, hi), f"a number from {lo} to {hi}. Metres, not mm or inches.")
    say("   Camera lever arm from the CG: forward, right, down, metres (x,y,z). Enter keeps.")
    value("camera_offset_body_m", arm, "three numbers in metres, each 0.5 or less.")
    say("   Camera tilt: the mount, degrees UP. calibrate_camera.py writes 0 for a camera nobody measured; a mount\n"
        "   that is not level is measured with tools/survey/camera_tilt_survey.py. Enter keeps.")
    value("camera_tilt_deg", within(-90.0, 90.0), "degrees up, from -90 to 90.")
    if not changed:
        say("   kept.")
        return s.note("tape: all kept")
    write_json(live, d, indent=4)
    s.note(f"tape: {'; '.join(changed)} in `{s.wrote(live)}`")


# ---------------------------------------------------------------------------------------
# mask
# ---------------------------------------------------------------------------------------
def step_mask(s):
    dump = s.archive_dir / "fc_dump_all.txt"                # today's backup, else the newest dump the repo has
    dump = dump if dump.is_file() else newest(s.fc_dir, "*/dump_all.txt")
    live = dump_setting(dump.read_text(encoding="utf-8", errors="replace"), "msp_override_channels_mask") if dump else None
    if live in (None, "0"):
        mask = "15"
        say(f"   The FC's mask is {'0' if live else 'not known (no dump names it)'}: with 0 the flight code's sticks never reach the FC. Asking for 15,\n"
            "   all four sticks, which every profile flies; it is SET and saved. The FC reboots once or twice.", YEL)
    else:
        mask = live
        say(f"   The FC's mask is {mask} ({dump.relative_to(REPO).as_posix()}); asking for the same, so nothing is set -- this only\n"
            "   leaves PREFLIGHT a dump taken after the recalibration. The FC reboots once or twice.")
    port_free(s)
    before = set((ssh_out(s, f"ls -1 ~/target/fc_config/{s.drone} 2>/dev/null") or "").split())
    ok = board_step(s, f"python3 -u ~/target/msp/fc_override_mask.py {mask} --date {s.date} --why after_recal", "the mask dump")
    new = sorted(set((ssh_out(s, f"ls -1 ~/target/fc_config/{s.drone} 2>/dev/null") or "").split()) - before)
    if not ok or not new:
        s.owed.append(f"on {s.drone}, `python3 ~/target/msp/fc_override_mask.py {mask} --date {s.date} --why after_recal`: "
                      "no post-recalibration dump was taken")
        return s.note("mask: no dump taken")
    folder = new[-1]
    s.fc_dir.mkdir(parents=True, exist_ok=True)
    subprocess.call(["scp", "-q", "-r", f"{s.host}:~/target/fc_config/{s.drone}/{folder}", str(s.fc_dir)])
    got = s.fc_dir / folder / "dump_all.txt"
    zero = dump_setting(got.read_text(encoding="utf-8", errors="replace"), "acc_calibration") if got.is_file() else None
    say(f"   {folder}: acc_calibration = {zero}, mask {mask}", GRN if got.is_file() else RED)
    if got.is_file():
        s.wrote(got)
    others = [p.parent.name for p in s.fc_dir.glob("*/dump_all.txt") if p.parent.name != folder]
    if got.is_file() and others:
        s.owed.append(f"{s.drone} now has {len(others) + 1} FC dumps: name `fc_dump: {folder}` in its run files (a run that names none is "
                      f"refused, and one that names {', '.join(others)} checks the FC as it was)")
    s.note(f"mask: `{folder}` on the board and in `onboard/fc_config/{s.drone}/`; `acc_calibration = {zero}`, mask {mask}")


# ---------------------------------------------------------------------------------------
STEP_FUNCS = {"archive": step_archive, "backup": step_backup, "accel": step_accel, "static": step_static,
              "camera": step_camera, "tape": step_tape, "mask": step_mask}
STEP_TITLES = {
    "archive": "archive what is live now (laptop only)",
    "backup": "FC configuration backup",
    "accel": "accelerometer, six sides",
    "static": "static IMU log",
    "camera": "camera intrinsics (ChArUco)",
    "tape": "tape measurements",
    "mask": "post-recalibration FC dump for PREFLIGHT",
}
NEEDS_BOARD = {"backup", "accel", "static", "camera", "mask"}


def write_summary(s, ran):
    path = s.cal_dir / f"{s.date}_recal_session.md"
    fresh = not path.exists()
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        if fresh:
            fh.write(f"# {s.drone}: recalibration session, {s.date}\n\nWritten by `./cal {s.drone}`; one block per invocation.\n")
        fh.write(f"\n## {datetime.datetime.now():%H:%M} — steps: {', '.join(ran) or 'none'} (ssh {s.host})\n\n")
        fh.writelines(f"- {ln}\n" for ln in s.lines)
        if s.owed:
            fh.write("\nStill by hand:\n\n")
            fh.writelines(f"- {ln}\n" for ln in s.owed)
    s.wrote(path)
    return path


def main(argv=None):
    known = sorted(p.name for p in (REPO / "calibration").iterdir() if p.is_dir())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("drone", help=f"{', '.join(known)}, or a new drone's name (its calibration/ folder is made)")
    ap.add_argument("--wifi", action="store_true", help="ssh DRONE-wifi instead of the USB alias DRONE")
    ap.add_argument("--host", help="this ssh alias for the board (docs/getting-started/setup.md)")
    ap.add_argument("--from", dest="start", choices=STEPS, help="begin at this step")
    ap.add_argument("--only", help="comma-separated steps, e.g. camera,tape")
    ap.add_argument("--date", default=f"{datetime.date.today():%Y-%m-%d}", help="the session's date (default: the laptop's; the board has no RTC)")
    ap.add_argument("--config", default=str(REPO / "calibration" / "cal.yaml"))
    ap.add_argument("--flightlogs", help="the recorded runs' root (default: local.yaml's `flightlogs:`)")
    ap.add_argument("--list", action="store_true", help="print the steps and exit")
    a = ap.parse_args(argv)

    steps = STEPS[STEPS.index(a.start):] if a.start else list(STEPS)
    if a.only:
        steps = [x.strip() for x in a.only.split(",")]
        unknown = [x for x in steps if x not in STEPS]
        if unknown:
            ap.error(f"unknown step(s) {unknown}; the steps are {STEPS}")
        steps = [x for x in STEPS if x in steps]
    if a.list:
        for i, name in enumerate(STEPS, 1):
            print(f"  {i}. {name:8} {STEP_TITLES[name]}")
        return 0

    if a.drone not in known:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", a.drone):
            ap.error(f"drone {a.drone!r}: a new drone's name is lower-case letters, digits and _")
        try:
            new = yes(f"{a.drone} has no calibration/ folder (there are {', '.join(known)}). Is it a NEW drone?")
        except Quit:
            new = False
        if not new:
            return 1
        (REPO / "calibration" / a.drone).mkdir()
    with open(a.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    s = Session(a.drone, a.host or (f"{a.drone}-wifi" if a.wifi else a.drone), a.date, cfg, a.flightlogs)
    os.system("")                                  # Windows: turns on ANSI colours in a plain console
    say(f"{BOLD}./cal {a.drone}{OFF} -- {a.date}, steps: {', '.join(steps)}")
    say("Props OFF. Battery in, FC disarmed, this drone alone on the link.\n", YEL)
    if NEEDS_BOARD & set(steps):
        check_board(s)

    ran = []
    try:
        for i, name in enumerate(steps, 1):
            say(f"\n== {i}/{len(steps)}  {name}: {STEP_TITLES[name]}", GRN)
            k = ask("   [Enter] go / [s]kip / [q]uit", "\rsq") if name != "archive" else "\r"
            if k == "q":
                raise Quit
            if k == "s":
                s.note(f"{name}: skipped")
                continue
            STEP_FUNCS[name](s)
            ran.append(name)
    except (Quit, KeyboardInterrupt):
        say("\nstopped.", YEL)
    finally:
        if ran or s.lines:
            path = write_summary(s, ran)
            say(f"\n== done: {', '.join(ran) or 'nothing ran'}", GRN)
            say(f"   the session, in words: {path.relative_to(REPO).as_posix()}")
            if s.changed:
                say("   written in the repo (nothing committed):")
                for rel in s.changed:
                    say(f"     {rel}")
            say("   owed:")
            for ln in s.owed:
                say(f"     - {ln}")
            say(f"     - the numbers into calibration/{a.drone}/README.md and its column in calibration/README.md\n"
                f"     - git add calibration onboard/fc_config onboard/autonomy.yaml && git commit\n"
                f"     - ./sync-drone.sh {a.drone} push      (the board reads calibration/{a.drone}/ and autonomy.yaml from ITS copy)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
