#!/usr/bin/env python3
"""Dump every module-level constant of the flight modules, for one parameter configuration.

The gate for the env -> flight_client/params.yaml move (2026-09-21): the move is a PURE MOVE,
so for any configuration the constants every flight module ends up with must be IDENTICAL
whether the configuration arrived through the environment (the old tree) or through
params.override (the new one). This script produces the dump; `diff` is the comparison.

    python3 tools/params_audit.py dump --config CFG.json --out after.txt
    python3 tools/params_audit.py parse-args-params --out CFG.json -- --drone frodo --profile course ...

Nothing in this repository reads an environment variable (flight_client/params.py refuses one
named like a parameter; 2026-10-02: no script, tool or test reads one of ours either), so this
file has only the `params` side. The `env` side of the audit (`--mode env`, `parse-args-env`)
drove a checkout of a revision from BEFORE the move, whose modules read their tunables from
os.environ at import; that revision carries its own copy of this file (the one that proved the
move a pure move), which is where to rerun it.

CFG.json is {NAME: "string value"}: the overrides to apply. Strings on purpose -- the
environment only ever had strings, and the loader must parse each the way the old reader did.

The dump imports the modules in the MAIN PROCESS's order (start_sequence first: it carries a
VIS_OBSERVE_BUDGET_MS default of its own), then records every module global that is plain data
(bool, int, float, str, None, tuple/list/dict of those, ndarray, dataclass instance), plus the
values that are read at CALL time rather than at import (detector_mode(), the v2 speed knobs,
the two RELOC_ARM_* the C++ asks Python for).
"""
import argparse
import dataclasses
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in ("onboard/msp", "onboard", "flight_client"):
    _q = os.path.join(REPO, _p)
    if _q not in sys.path:
        sys.path.insert(0, _q)

MODULES = ("start_sequence", "qprint", "camera_model", "eskf15", "gate_prior",
           "gate_segment_v2", "gate_verdict_v2", "gate_localize_filter_v2", "gate_corners_v2",
           "gate_v2_native", "gate_detector", "gate_native", "map_fusion", "yaw_plan",
           "gate_hold", "vision_proc")


def _plain(v, depth=0):
    """repr of plain data, None for anything else (functions, modules, classes, handles)."""
    import numpy as np
    if v is None or isinstance(v, (bool, int, float, str)):
        return repr(v)
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return repr(v.item())
    if isinstance(v, np.ndarray):
        if v.size > 64:
            return None
        return "ndarray%s" % repr(v.tolist())
    if depth > 3:
        return None
    if isinstance(v, (tuple, list, set, frozenset)):
        items = sorted(v, key=repr) if isinstance(v, (set, frozenset)) else v
        parts = [_plain(x, depth + 1) for x in items]
        if any(p is None for p in parts) or len(parts) > 64:
            return None
        return "%s[%s]" % (type(v).__name__, ", ".join(parts))
    if isinstance(v, dict):
        if len(v) > 64:
            return None
        parts = []
        for k in sorted(v, key=repr):
            pk, pv = _plain(k, depth + 1), _plain(v[k], depth + 1)
            if pk is None or pv is None:
                return None
            parts.append("%s: %s" % (pk, pv))
        return "dict{%s}" % ", ".join(parts)
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return _plain(dataclasses.asdict(v), depth + 1)
    return None


def dump(cfg, out):
    import params
    params.override(dict(cfg), "params_audit")
    import importlib
    lines = []
    mods = {}
    for name in MODULES:
        try:
            mods[name] = importlib.import_module(name)
        except Exception as e:                       # noqa: BLE001  the failure IS the datum
            lines.append("%s: IMPORT FAILED %s: %s" % (name, type(e).__name__, e))
    for name in MODULES:
        m = mods.get(name)
        if m is None:
            continue
        for k in sorted(vars(m)):
            if k.startswith("__") or k in ("_envf", "_envb", "_env3"):
                continue
            r = _plain(vars(m)[k])
            if r is not None and " at 0x" not in r:
                lines.append("%s.%s = %s" % (name, k, r))
        # default-constructed config dataclasses: a default that is an env read lands here
        for k in sorted(vars(m)):
            v = vars(m)[k]
            if isinstance(v, type) and dataclasses.is_dataclass(v) and v.__module__ == name:
                try:
                    lines.append("%s.%s() = %s" % (name, k, _plain(v())))
                except Exception as e:               # noqa: BLE001
                    lines.append("%s.%s() RAISED %s" % (name, k, type(e).__name__))
    # --- read at CALL time, not at import
    def call(label, fn):
        try:
            lines.append("call %s = %s" % (label, _plain(fn())))
        except Exception as e:                       # noqa: BLE001
            lines.append("call %s RAISED %s: %s" % (label, type(e).__name__, e))
    gd, gv, ek = mods.get("gate_detector"), mods.get("gate_v2_native"), mods.get("eskf15")
    if gd is not None:
        call("gate_detector.detector_mode()", gd.detector_mode)
        if hasattr(gd, "localize_filter_state"):
            call("gate_detector.localize_filter_state()", gd.localize_filter_state)
    if gv is not None:
        call("gate_v2_native.speed_off()", gv.speed_off)
        call("gate_v2_native.threads()", gv.threads)
        call("gate_v2_native._seg_cpp_only()", gv._seg_cpp_only)
        call("gate_v2_native.pipeline_enabled()", gv.pipeline_enabled)
        call("gate_v2_native.speed_config()", gv.speed_config)
        call("gate_v2_native.far_bearing_only()", gv.far_bearing_only)
    if ek is not None:
        call("eskf15._envf('RELOC_ARM_SIG_V', 0.0)", lambda: ek._envf("RELOC_ARM_SIG_V", 0.0))
        call("eskf15._envf('RELOC_ARM_SIG_TH', 0.11)", lambda: ek._envf("RELOC_ARM_SIG_TH", 0.11))
        call("eskf15.ESKF15 class", lambda: "%s.%s" % (ek.ESKF15.__module__, ek.ESKF15.__name__))
    if gd is not None:
        call("gate_detector.GateDetector class",
             lambda: "%s.%s" % (gd.GateDetector.__module__, gd.GateDetector.__name__))
        call("gate_detector.GateDetector mro",
             lambda: [c.__module__ + "." + c.__name__ for c in gd.GateDetector.__mro__])
    vp = mods.get("vision_proc")
    if vp is not None and gd is not None:
        call("vision_proc._screens(gate_detector)", lambda: vp._screens(gd))
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("params_audit: %d lines -> %s" % (len(lines), out))


def parse_args_cfg(argv, out):
    """The parameter configuration start_sequence's parse_args produces for one command line:
    params.snapshot()'s non-default entries."""
    from seqlib import args as sargs
    sargs.parse_args(argv)
    import params
    cfg = {k: str(e["value"]) for k, e in params.snapshot().items() if e["source"] != params.FILE_SOURCE}
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cfg, f, indent=1, sort_keys=True)
        f.write("\n")
    print("params_audit: %d names -> %s" % (len(cfg), out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--config", required=True)
    d.add_argument("--out", required=True)
    p = sub.add_parser("parse-args-params")
    p.add_argument("--out", required=True)
    p.add_argument("argv", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.cmd == "dump":
        with open(a.config, encoding="utf-8") as f:
            cfg = json.load(f)
        dump(cfg, a.out)
    else:
        argv = [t for t in a.argv if t != "--"] if a.argv[:1] == ["--"] else a.argv
        parse_args_cfg(argv, a.out)


if __name__ == "__main__":
    main()
