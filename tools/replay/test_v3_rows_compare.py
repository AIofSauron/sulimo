"""test_v3_rows_compare.py: tools/replay/v3_rows_compare.py, the frame-by-frame check that V3's speed switches (v3_cuda,
v3_classical_thread; docs/runbooks/fly-v3.md "V3 on the GPU") leave every published sighting unchanged. Identical files pass; a
moved position, a lost or added sighting and a changed method each fail; a tolerance passes only the moved position."""
import json
import os
import subprocess
import sys
import tempfile

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v3_rows_compare.py")


def _s(pos, method="v2", ranged=True, sigma=0.1):
    return dict(pos=pos, has_normal=True, normal=[0.0, 0.0, 1.0], range_trusted=ranged, range_sigma=sigma, method=method)


def _write(d, name, frames):
    p = os.path.join(d, name)
    with open(p, "w", encoding="utf-8") as f:
        for k, ss in frames:
            f.write(json.dumps(dict(k=k, n=len(ss), cands=len(ss), s=ss)) + "\n")
    return p


def _run(a, b, *extra):
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "o.json")
        r = subprocess.run([sys.executable, TOOL, a, b, "--json", out, *extra], capture_output=True, text=True, timeout=60)
        with open(out, encoding="utf-8") as f:
            return r.returncode, json.load(f), r.stdout


BASE = [(0, [_s([1.0, 2.0, 3.0])]), (1, []), (2, [_s([4.0, 5.0, 6.0]), _s([7.0, 8.0, 9.0], method="classical", ranged=False)])]


def test_identical_files_pass():
    with tempfile.TemporaryDirectory() as d:
        a, b = _write(d, "a.jsonl", BASE), _write(d, "b.jsonl", BASE)
        rc, j, _ = _run(a, b)
        assert rc == 0 and j["identical"] == 3 and j["ok"] and j["ranged_a"] == j["ranged_b"] == 2


def test_a_moved_position_fails_unless_within_the_tolerance():
    moved = [BASE[0], BASE[1], (2, [_s([4.0, 5.0, 6.0 + 1e-6]), BASE[2][1][1]])]
    with tempfile.TemporaryDirectory() as d:
        a, b = _write(d, "a.jsonl", BASE), _write(d, "b.jsonl", moved)
        rc, j, _ = _run(a, b)
        assert rc == 1 and j["numbers_differ"] == 1 and abs(j["max_dpos_m"] - 1e-6) < 1e-9
        rc, j, _ = _run(a, b, "--tol-m", "1e-5")
        assert rc == 0 and j["ok"]


def test_a_lost_sighting_or_a_changed_method_fails_whatever_the_tolerance():
    lost = [BASE[0], BASE[1], (2, [BASE[2][1][0]])]
    meth = [(0, [_s([1.0, 2.0, 3.0], method="partial")]), BASE[1], BASE[2]]
    with tempfile.TemporaryDirectory() as d:
        a = _write(d, "a.jsonl", BASE)
        for name, other, frame in (("lost", lost, 2), ("meth", meth, 0)):
            b = _write(d, name + ".jsonl", other)
            rc, j, _ = _run(a, b, "--tol-m", "1.0")
            assert rc == 1 and j["structure_differs"] == 1 and j["structure_frames"] == [frame], name
