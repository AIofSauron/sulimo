#!/usr/bin/env python3
"""fc_override_mask.py against the fake Betaflight of test_fc_cli.py: the 2026-09-18
situation (the FC on one mask, the newest dump on another, an empty folder made for the
right one), then the no-change run, then the stale-date refusal. No hardware.

    python3 test_fc_override_mask.py
"""
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fc_cli  # noqa: E402
import fc_override_mask as fom  # noqa: E402
import test_fc_cli  # noqa: E402

OLD_DUMP = "\n".join(["# dump all", *test_fc_cli.FakeFC.AUX, "set msp_override_channels_mask = 4", "save", ""])


def main():
    fails = []
    quiet = []

    def chk(cond, label, extra=""):
        print(("PASS " if cond else "FAIL ") + label + (f"  {extra}" if extra else ""))
        if not cond:
            fails.append(label)

    fake = test_fc_cli.install()
    fake.saved["msp_override_channels_mask"] = [4]
    fake.ram = dict(fake.saved)
    root = tempfile.mkdtemp(prefix="fc_config_")
    try:
        cfg = os.path.join(root, "frodo")
        os.makedirs(os.path.join(cfg, "2026-09-17_2_mask4_throttle_only"))
        with open(os.path.join(cfg, "2026-09-17_2_mask4_throttle_only", "dump_all.txt"), "w") as f:
            f.write(OLD_DUMP)
        os.makedirs(os.path.join(cfg, "2026-09-17_3_mask15_all_sticks"))       # the empty folder of 2026-09-18
        common = ["--port", "FAKE", "--drone", "frodo", "--fc-config", root]

        # -- the stale date is refused before the FC is touched -------------------------
        n_log = len(fake.log)
        try:
            fom.main(["15", "--date", "2026-09-16", *common], echo=quiet.append)
            chk(False, "a folder that would not sort last is refused")
        except fc_cli.CliError as e:
            chk("sort before 2026-09-17_2_mask4_throttle_only" in str(e) and "--date" in str(e),
                "a folder that would not sort last is refused, naming the folder and --date", str(e)[:80])
        chk(len(fake.log) == n_log, "the refusal never opened the CLI")

        # -- FC on 4, wanted 15: set, save, dump ----------------------------------------
        t0 = time.monotonic()
        rc = fom.main(["15", "--date", "2026-09-18", "--why", "all sticks", *common], echo=quiet.append)
        chk(rc == 0, "set-and-dump run exits 0", f"rc {rc}")
        chk(fake.saved["msp_override_channels_mask"] == [15] and fake.saves == 1, "the mask was set and saved once",
            f"saved {fake.saved['msp_override_channels_mask']}, saves {fake.saves}")
        i = fake.log.index("set msp_override_channels_mask = 15")
        chk(fake.log[i - 2:i + 2] == ["status", "get msp_override_channels_mask", "set msp_override_channels_mask = 15", "save"],
            "session 1: the armed check, get, set, save", fake.log[i - 2:i + 2])
        chk(fake.log[i + 2:i + 4] == ["version", "status"] and "dump all" in fake.log[i + 2:] and fake.log[-1] == "exit",
            "session 2: the backup, left with exit", fake.log[i + 2:])
        folder = os.path.join(cfg, "2026-09-18_1_mask15_all_sticks")
        chk(os.path.exists(os.path.join(folder, "dump_all.txt")), "dump written to <date>_1_mask15_all_sticks", folder)
        chk(set(os.listdir(folder)) == {"version.txt", "status.txt", "get_acc_calibration.txt", "diff_all.txt", "dump_all.txt"},
            "the five backup files", sorted(os.listdir(folder)))
        with open(os.path.join(folder, "dump_all.txt")) as f:
            chk("set msp_override_channels_mask = 15" in f.read(), "the dump carries the new mask")
        chk(fom.dumps_in(cfg) == [os.path.join(folder, "dump_all.txt")], "it is the drone's only dump")
        chk(any(ln.startswith("PASS override mask and switches: mask 15 (0b1111: roll+pitch+throttle+yaw)") for ln in quiet),
            "the sequence's own check passes on it", [ln for ln in quiet if "override mask" in ln][-1:])

        # -- FC already on 15: one session, dump only ----------------------------------
        quiet.clear()
        n_log = len(fake.log)
        rc = fom.main(["15", "--date", "2026-09-18", *common], echo=quiet.append)
        chk(rc == 0, "no-change run exits 0", f"rc {rc}")
        chk(fake.saves == 1 and "save" not in fake.log[n_log:], "nothing saved when the mask is already right")
        chk(fake.log[n_log:n_log + 3] == ["status", "get msp_override_channels_mask", "version"] and fake.log[-1] == "exit",
            "one session: the armed check, get, then the backup, then exit", fake.log[n_log:n_log + 3])
        chk(os.path.exists(os.path.join(cfg, "2026-09-18_2_mask15", "dump_all.txt")), "second dump of the day is _2_")
        chk(len(fom.dumps_in(cfg)) == 2, "two dumps now: the sequence will want one named")

        # -- wanted 4 again: the read-back on the dump ----------------------------------
        quiet.clear()
        rc = fom.main(["4", "--date", "2026-09-18", "--why", "throttle_only", *common], echo=quiet.append)
        chk(rc == 0 and fake.saved["msp_override_channels_mask"] == [4] and fake.saves == 2, "back to 4: set, saved, dumped")
        chk(any("mask 4 (0b100: throttle)" in ln and ln.startswith("PASS") for ln in quiet), "the check passes for 4 against 4")
        chk(time.monotonic() - t0 < 30, "runs in reasonable time", f"{time.monotonic() - t0:.1f} s")
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print()
    if fails:
        print("FAILURES:", ", ".join(fails))
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
