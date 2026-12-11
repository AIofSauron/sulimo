#!/usr/bin/env python3
"""The --gate-detector names are declared ONCE, in flight_client/aigp/registry.py, and every
reader takes them from there. This fails when any reader holds a list of its own.

CLAUDE.md: "one declared list of legal names that the CLI, the shell loader and the board all
read" -- three hand-kept copies is how runs 0120-0135 flew the wrong yaw law. Until 2026-10-13 the
detector's names were in four places (gate_detector, gate_hold, seqlib.args' choices and its alias
map) and `./run` named the V3 preset in a `case` of its own.

The readers, each checked to be THE declared object or exactly its contents:
  gate_detector.GATE_DETECTOR_MODES / _ALIASES     the map path's resolver
  gate_hold.GATE_DETECTOR_MODES / _ALIASES         the single gate's resolver (stdlib-importable)
  seqlib.args  --gate-detector choices              the CLI, which is the board's PREFLIGHT parse
  detector_presets.NAMES                            the presets (it refuses to import on a mismatch)
  aigp/names.py detector, detector_preset           the declared lists, printed on any laptop python
and a scan of the stack's source for a re-typed list: a bracketed literal holding three or more of
the names, or a shell `case` arm / test naming one.

Run it: python onboard/test_detector_names.py   (or under pytest; seconds, no hardware). It needs
gate_detector importable (cv2, numpy): the aigp env, WSL or the board.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FC = os.path.join(REPO, "flight_client")
for _p in (HERE, FC, os.path.join(HERE, "msp")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aigp import registry as R                      # noqa: E402

# where a copy of the names would be a READER's copy (tests state expectations and may name modes)
SCAN_DIRS = ("flight_client", "onboard", "tools", "native")
SCAN_TOP = ("sync-drone.sh",)
SKIP_PARTS = ("deprecated", "jetson-mirror", "website", "__pycache__", "third_party", "vendor", "build")
DECLARED = os.path.join("flight_client", "aigp", "registry.py")


def _names():
    return set(R.DETECTOR_MODE_NAMES) | set(R.DETECTOR_MODE_ALIASES) | set(R.DETECTOR_PRESET_NAMES)


def _source_files():
    for top in SCAN_TOP:
        p = os.path.join(REPO, top)
        if os.path.isfile(p):
            yield top
    for d in SCAN_DIRS:
        for root, dirs, files in os.walk(os.path.join(REPO, d)):
            dirs[:] = [x for x in dirs if x not in SKIP_PARTS]
            for f in files:
                if f.startswith("test_") or not f.endswith((".py", ".sh", ".cpp", ".h", ".hpp")):
                    continue
                rel = os.path.relpath(os.path.join(root, f), REPO)
                if rel != DECLARED:
                    yield rel


def scan_for_copies(names=None):
    """[(file, line, text)] of every place the source re-types the names: a bracketed literal (a
    tuple, list, set, dict or C++ initialiser) holding three or more distinct names, or -- in a
    shell file -- a `case` arm or a `[ ... = NAME ]` test naming one."""
    names = names or _names()
    alt = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
    lit = re.compile(r"""(['"])(%s)\1""" % alt)
    brackets = re.compile(r"[\(\[\{][^\(\)\[\]\{\}]*[\)\]\}]", re.S)
    sh_case = re.compile(r"""^\s*['"]?(%s)['"]?\s*(\|\s*['"]?[\w-]+['"]?\s*)*\)""" % alt)
    sh_test = re.compile(r"""(=|!=|==)\s*['"]?(%s)['"]?\s*\]""" % alt)
    hits = []
    for rel in _source_files():
        try:
            text = open(os.path.join(REPO, rel), encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for m in brackets.finditer(text):
            found = {g[1] for g in lit.findall(m.group(0))}
            if len(found) >= 3:
                line = text.count("\n", 0, m.start()) + 1
                hits.append((rel, line, " ".join(m.group(0).split())[:120]))
        if rel.endswith(".sh") or rel in SCAN_TOP:
            for i, ln in enumerate(text.splitlines(), 1):
                if ln.lstrip().startswith("#"):
                    continue
                if sh_case.search(ln) or sh_test.search(ln):
                    hits.append((rel, i, ln.strip()[:120]))
    return hits


def run_checks():
    fails = []

    def chk(ok, what, extra=""):
        print(("PASS " if ok else "FAIL ") + what + ("  " + str(extra) if extra != "" else ""))
        if not ok:
            fails.append(what)

    modes, aliases, presets = R.DETECTOR_MODE_NAMES, R.DETECTOR_MODE_ALIASES, R.DETECTOR_PRESET_NAMES
    print("--- the declaration itself")
    chk(len(set(modes)) == len(modes), "no mode is declared twice", modes)
    chk(all(t in modes and a not in modes for a, t in aliases.items()),
        "every alias names a declared mode and is not itself one", aliases)
    chk(not (set(presets) & (set(modes) | set(aliases))), "a preset is neither a mode nor an alias", presets)
    chk(R.detector_choices() == modes + tuple(aliases) + presets, "detector_choices = modes + aliases + presets",
        R.detector_choices())

    print("--- every reader takes the declared object")
    import gate_hold
    chk(gate_hold.GATE_DETECTOR_MODES is modes, "gate_hold.GATE_DETECTOR_MODES is aigp.registry's",
        gate_hold.GATE_DETECTOR_MODES)
    chk(gate_hold.GATE_DETECTOR_MODE_ALIASES is aliases, "gate_hold.GATE_DETECTOR_MODE_ALIASES is aigp.registry's",
        gate_hold.GATE_DETECTOR_MODE_ALIASES)
    import gate_detector
    chk(gate_detector.GATE_DETECTOR_MODES is modes, "gate_detector.GATE_DETECTOR_MODES is aigp.registry's",
        gate_detector.GATE_DETECTOR_MODES)
    chk(gate_detector.GATE_DETECTOR_MODE_ALIASES is aliases,
        "gate_detector.GATE_DETECTOR_MODE_ALIASES is aigp.registry's", gate_detector.GATE_DETECTOR_MODE_ALIASES)
    import detector_presets
    chk(tuple(detector_presets.NAMES) == tuple(presets), "detector_presets.NAMES = DETECTOR_PRESET_NAMES",
        (detector_presets.NAMES, presets))
    chk(all(detector_presets.base_mode(p) in modes for p in presets), "every preset's base is a declared mode",
        [detector_presets.base_mode(p) for p in presets])
    from seqlib import args as sargs
    act = [a for a in sargs.build_parser()._actions if "--gate-detector" in a.option_strings]
    choices = list(act[0].choices) if act else None
    chk(choices == list(R.detector_choices()), "--gate-detector choices = detector_choices()",
        (choices, R.detector_choices()))
    for alias, target in aliases.items():
        chk(gate_hold.resolve_mode(alias) == target == gate_detector.resolve_mode(alias),
            "both resolvers map %r to %r" % (alias, target))

    print("--- aigp/names.py, run on this python")
    for kind, want in (("detector", R.detector_choices()), ("detector_preset", presets)):
        out = subprocess.run([sys.executable, os.path.join(FC, "aigp", "names.py"), kind],
                             capture_output=True, text=True)
        got = tuple(x.strip() for x in out.stdout.splitlines() if x.strip())
        chk(out.returncode == 0 and got == tuple(want), "names.py %s prints the declared list" % kind,
            (out.returncode, got, out.stderr.strip()[-200:]))

    print("--- nothing in the stack re-types the names")
    hits = scan_for_copies()
    for h in hits:
        print("     %s:%d  %s" % h)
    chk(not hits, "no hand-kept list of detector names outside %s" % DECLARED, "%d found" % len(hits))
    return fails


def test_detector_names():
    fails = run_checks()
    assert not fails, fails


if __name__ == "__main__":
    f = run_checks()
    print()
    print("FAILED: %s" % f if f else "all checks passed")
    sys.exit(1 if f else 0)
