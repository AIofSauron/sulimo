#!/usr/bin/env python3
"""tools/replay/containment.py can pass, and can fail by exactly the amount it should.

    python3 -m pytest tools/replay/test_containment.py                 a synthetic run (always)
    python3 tools/replay/test_containment.py [A.parquet]               ... and, given one, a real
                                                                       v1pv2_frames.py --mode every output

Three self-checks, on the synthetic run and on the real one alike:
  1. A against itself: 0 violations, 0 extras.
  2. A against a copy with every 50th published row dropped: exactly as many violations as rows
     dropped, every one `missing`.
  3. A against a copy with reproj_px + 0.01 on every range-trusted published row with a pose:
     exactly that many violations, every one `reproj`.
"""
import copy
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import containment as C  # noqa: E402


def synthetic():
    """60 frames, 1-3 gates a frame, side by side (no two boxes overlap), the three classes."""
    rows = []
    for f in range(60):
        for g in range(1 + f % 3):
            cls = (f + g) % 3            # 2 range-trusted, 1 pose only, 0 bearing
            x = 50.0 + 300.0 * g
            rows.append(dict(frame_id=f, published=True, src="v2" if g % 2 else "classical",
                             method="v2+pnp+trusted+outer" if g % 2 else "hsv+edges+solvepnp",
                             range_m=2.0 + 5.0 * g + 0.1 * f, x1=x, y1=100.0, x2=x + 120.0, y2=220.0,
                             range_trusted=cls == 2, pose_trusted=(cls >= 1) if g % 2 else None,
                             nx=(-1.0 if cls >= 1 else math.nan), reproj_px=(0.5 + 0.01 * f if cls >= 1 else math.nan),
                             verdict="gate" if g % 2 else "", map_gate=str(g + 1), map_status="matched",
                             out_rank=g))
            rows.append(dict(rows[-1], published=False, out_rank=-1, x1=x + 5, x2=x + 125))   # unpublished: ignored
    return rows


def self_checks(a_rows, label):
    """[(name, expected, got)] of the three checks on rows a_rows."""
    out = []
    r = C.contain(a_rows, a_rows)
    out.append((f"{label}: A vs A violations", 0, len(r["violations"])))
    out.append((f"{label}: A vs A extras", 0, len(r["extras"])))

    pub = [i for i, x in enumerate(a_rows) if x["published"]]
    drop = set(pub[49::50])
    b = [x for i, x in enumerate(a_rows) if i not in drop]
    r = C.contain(a_rows, b)
    out.append((f"{label}: every 50th published row dropped ({len(drop)}): violations", len(drop),
                len(r["violations"])))
    out.append((f"{label}: ... of kind missing", len(drop), sum(1 for v in r["violations"] if v["kind"] == "missing")))

    b = copy.deepcopy(a_rows)
    n = 0
    for x in b:
        if x["published"] and x["range_trusted"] and C.has_pose(x):
            x["reproj_px"] = float(x["reproj_px"]) + 0.01
            n += 1
    r = C.contain(a_rows, b)
    out.append((f"{label}: reproj + 0.01 on {n} range-trusted rows: violations", n, len(r["violations"])))
    out.append((f"{label}: ... of kind reproj", n, sum(1 for v in r["violations"] if v["kind"] == "reproj")))
    return out


def _assert(checks):
    bad = [f"{name}: expected {exp}, got {got}" for name, exp, got in checks if exp != got]
    assert not bad, "\n".join(bad)


def test_synthetic():
    rows = synthetic()
    checks = self_checks(rows, "synthetic")
    # the synthetic run's own numbers: 120 published rows -> 2 dropped; 40 range-trusted with a pose
    assert sum(1 for x in rows if x["published"]) == 120
    assert checks[2][1] == 2, checks[2]
    assert checks[4][1] == 40, checks[4]
    _assert(checks)


def test_class_and_gate():
    rows = [r for r in synthetic() if r["published"]][:6]
    b = copy.deepcopy(rows)
    b[0]["range_trusted"] = False                 # 2 -> 1 (it keeps its normal): weaker
    b[1]["map_gate"] = "9b"                       # another gate
    r = C.contain(rows, b)
    kinds = sorted(v["kind"] for v in r["violations"])
    want = sorted(k for k in (("class" if C.strength(rows[0]) == 2 else None), "gate") if k)
    assert kinds == want, f"expected {want}, got {kinds}"


def test_refuses_two_replays(tmp_path):
    """A and B joined to different replays: refused (exit 2) unless --different-replays."""
    import json
    import subprocess
    pa = __import__("v1pv2_frames")._pyarrow()
    rows = [r for r in synthetic() if r["published"]][:6]
    paths = {}
    for name, rep in (("a", "/rep/off"), ("b", "/rep/on"), ("c", "/rep/off")):
        p = str(tmp_path / f"{name}.parquet")
        pa.parquet.write_table(pa.Table.from_pylist(rows), p)
        with open(p[:-len(".parquet")] + ".json", "w") as fh:
            json.dump({"replay_dir": rep}, fh)
        paths[name] = p
    tool = os.path.join(HERE, "containment.py")
    run = lambda *a: subprocess.run([sys.executable, tool, *a], capture_output=True, text=True).returncode
    assert run(paths["a"], paths["b"]) == 2, "different replays must be refused (exit 2)"
    assert run(paths["a"], paths["b"], "--different-replays") == 0, "--different-replays compares (0 violations)"
    assert run(paths["a"], paths["c"]) == 0, "the same replay compares (0 violations)"


def real(path):
    rows, _ = C.read(path)
    checks = self_checks(rows, os.path.basename(path))
    for name, exp, got in checks:
        print(f"{'PASS' if exp == got else 'FAIL'} {name}: expected {exp}, got {got}")
    return checks


if __name__ == "__main__":
    test_synthetic()
    print("PASS test_synthetic")
    test_class_and_gate()
    print("PASS test_class_and_gate")
    if len(sys.argv) > 1:
        _assert(real(sys.argv[1]))
