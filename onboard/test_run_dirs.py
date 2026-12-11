#!/usr/bin/env python3
"""Checks for run_dirs.py: NNNN_ names, no timestamps, numbers never reused after a clear.

    python3 test_run_dirs.py
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_dirs  # noqa: E402

fails = 0


def chk(ok, what, detail=""):
    global fails
    print(f"{'PASS' if ok else 'FAIL'}  {what}" + (f"  ({detail})" if detail and not ok else ""))
    fails += 0 if ok else 1


root = tempfile.mkdtemp(prefix="run_dirs_test_")
base = os.path.join(root, "flightlogs")
try:
    a = run_dirs.make_run_dir(base, "auto")
    chk(os.path.basename(a) == "0001_auto", "first run is 0001_auto", a)
    b = run_dirs.make_run_dir(base, "manual")
    chk(os.path.basename(b) == "0002_manual", "second run is 0002_manual", b)
    f = run_dirs.next_run_path(base, "override_check", ".json")
    chk(os.path.basename(f) == "0003_override_check.json" and os.path.isfile(f), "a numbered file shares the count", f)
    chk(os.path.basename(run_dirs.make_run_dir(base)) == "0004", "no name gives NNNN alone")
    chk(run_dirs.counter_path(base) == os.path.join(root, ".flightlogs_counter"), "counter sits beside the log directory")

    shutil.rmtree(base)
    os.makedirs(base)
    c = run_dirs.make_run_dir(base, "auto")
    chk(os.path.basename(c) == "0005_auto", "numbers continue after the logs are cleared", c)

    os.makedirs(os.path.join(base, "0022_20231121_211418_auto"))
    os.makedirs(os.path.join(base, "20231121_205734_bintest"))
    os.makedirs(os.path.join(base, "fc_backup_20231121_205738"))
    d = run_dirs.make_run_dir(base, "auto")
    chk(os.path.basename(d) == "0023_auto", "old NNNN_<stamp> names count, bare timestamps do not", d)

    os.remove(run_dirs.counter_path(base))
    e = run_dirs.make_run_dir(base, "auto")
    chk(os.path.basename(e) == "0024_auto", "without the counter file, the directory still numbers", e)

    with open(run_dirs.counter_path(base), "w") as fh:
        fh.write("99\n")
    g = run_dirs.make_run_dir(base, "flight")
    chk(os.path.basename(g) == "0100_flight", "a seeded counter wins over the directory", g)
finally:
    shutil.rmtree(root, ignore_errors=True)

print("ALL PASS" if not fails else f"{fails} FAIL")
sys.exit(1 if fails else 0)
