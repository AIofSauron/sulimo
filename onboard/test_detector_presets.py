#!/usr/bin/env python3
"""--gate-detector V3: the one switch that flies the V3 candidate (flight_client/detector_presets.py).

What must hold, each checked by the numbers in a FRESH interpreter (the parameter layers are
process-global, so one parse must never see another's):

  1. `--gate-detector V3` runs the BASE mode: GATE_DETECTOR_MODE V1pV2 in the worker's rows, and
     every preset parameter at the preset's value with the source `derived: --gate-detector V3`;
  2. no flag (V1pV2): every one of those parameters at params.yaml's default, from the file;
  3. an explicit layer beats the preset: an attempt's `params: {DET_V3_SEG_CHROMA: false}` flies
     V3 with the chroma arm off, the record names the attempt, and PREFLIGHT's arms line says
     "NOT the preset's";
  4. V3 on the camera without the C++ v2 (--native off) is REFUSED, naming the chroma arm (the
     Python v2 has no chroma segmentation and would fly without it); with the fake gate source
     (no detector) it parses;
  5. where the native modules are built (Linux / WSL / the board): the parameters reach the
     modules -- gate_detector's constants, the C++ v2 core's segment and localize dicts, the C++
     frame's config, the worker's console line and the ROS node's bundle section -- under V3,
     and NOT under V1pV2. Skipped (said so) where `_gate_v2_native` does not import.

Run: python onboard/test_detector_presets.py   (any interpreter that imports start_sequence;
part 6 needs the native modules). Exit 1 on a failure. Break it on purpose to see it fail:
drop the params.setdefault line in seqlib/args.py _derive_params and checks 1, 3, 5, 6 fail.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "flight_client"), os.path.join(HERE, "msp")]
import detector_presets as dp                                                   # noqa: E402

PRESET = dp.preset_params("V3")
LABEL = dp.label("V3")
BASE = ["--drone", "gollum", "--profile", "course_0185", "--native-cuda", "allow"]

fails = []


def chk(ok, what, extra=""):
    print(("PASS " if ok else "FAIL ") + what + ("  " + str(extra) if extra != "" else ""))
    if not ok:
        fails.append(what)


# The child: parse, then report what the worker would be handed. With `deep`, also import the
# flight modules the way the worker does and read what they hold.
CHILD = r'''
import json, sys
sys.path[:0] = %(paths)r
argv, keys = %(argv)r, %(keys)r
import params
out = {}
import contextlib, io
err = io.StringIO()
try:
    from seqlib import args as A
    with contextlib.redirect_stderr(err):
        a = A.parse_args(argv)
except SystemExit as e:
    print(json.dumps({"error": (err.getvalue().strip().splitlines() or [str(e)])[-1]})); sys.exit(0)
snap = params.snapshot()
out["gate_detector"], out["mode"] = a.gate_detector, a.gate_detector_mode
out["params"] = {k: snap[k] for k in keys + ["GATE_DETECTOR_MODE", "DET_CORNERS_V2", "DET_V2_NATIVE"]}
import start_sequence as ss
rows = ss.StartSequence._worker_params(type("S", (), {"a": a})())
out["rows"] = {r[0]: [r[1], r[2]] for r in rows}
import detector_presets as dp
out["arms_line"] = dp.arms_line(a.gate_detector, lambda k: params.get(k, live=True), lambda k: snap[k]["source"],
                                default=params.default)
out["export"] = [list(r) for r in rows]
print(json.dumps(out, default=str))
'''


# The worker's half, in ANOTHER fresh interpreter: vision_proc.worker's first act is
# params.apply_export(cfg['params']) and only then the flight imports. Prints the arms the
# modules hold. `skip` only when the C++ v2 module is not built here.
WORKER = r'''
import json, sys
sys.path[:0] = %(paths)r
rows = %(rows)r
try:
    import _gate_v2_native  # noqa: F401
except ImportError as e:
    print(json.dumps({"skip": str(e)})); sys.exit(0)
import params
params.apply_export(rows)
import gate_detector as gd, gate_v2_native as v2n, gate_native, camera_model as cm, vision_proc
det = gd.GateDetector(backend="hsv")
lc = gd.localize_config()
core = v2n.config(gd.CAMERA_MATRIX, cm.DIST_COEFFS, 960, 540, lcfg=lc)
fr = gate_native.frame_config(det, gd)
pub = det._publish_cfg()
sys.path.insert(0, %(ros)r)
import vision_cfg
b = vision_cfg.plain(vision_cfg.build(det))
print(json.dumps({
    "detector_mode": gd.detector_mode(), "MERGE_IOU": gd.MERGE_IOU,
    "FILTER_MIN_CONFIRMED": gd.DET_V2_FILTER_MIN_CONFIRMED, "localize.min_confirmed": lc.min_confirmed,
    "V3_PARTIAL_DIM": gd.V3_PARTIAL_DIM, "V3_PARTIAL_DIM_GROW": gd.V3_PARTIAL_DIM_GROW,
    "core.segment.chroma_shade": core["segment"].get("chroma_shade", False),
    "core.localize.colour_guard_fix": core["localize"].get("colour_guard_fix", False),
    "core.localize.min_confirmed": core["localize"].get("min_confirmed"),
    "frame.merge_iou": fr["merge_iou"], "frame.partial_dim": fr["partial_dim"],
    "frame.partial_dim_grow": fr["partial_dim_grow"], "publish.merge_iou": pub["merge_iou"],
    "frame.loose_fit_yields": fr["loose_fit_yields"], "frame.loose_fit_px": fr["loose_fit_px"],
    "frame.partial_upright": fr["partial_upright"], "publish.subset_centre": pub["subset_centre"],
    "frame.partial_edge_ends": fr["partial_edge_ends"], "frame.partial_edge_ends_max": fr["partial_edge_ends_max"],
    "ros.frame.partial_edge_ends": b["frame"]["partial_edge_ends"],
    "frame.partial_range_conditioning": fr["partial_range_conditioning"],
    "frame.partial_range_line_end_px": fr["partial_range_line_end_px"],
    "frame.partial_range_sigma_max": fr["partial_range_sigma_max"],
    "ros.frame.partial_range_conditioning": b["frame"]["partial_range_conditioning"],
    "frame.expo_norm": fr["expo_norm"], "frame.expo_norm_above": fr["expo_norm_above"],
    "frame.expo_norm_below": fr["expo_norm_below"],
    "ros.frame.expo_norm": b["frame"]["expo_norm"],
    "ros.frame.loose_fit_yields": b["frame"]["loose_fit_yields"],
    "ros.frame.partial_upright": b["frame"]["partial_upright"],
    "ros.publish.subset_centre": b["publish"]["subset_centre"],
    "ros.mode": b["mode"], "ros.frame.merge_iou": b["frame"]["merge_iou"],
    "ros.frame.partial_dim": b["frame"]["partial_dim"],
    "ros.detect.segment.chroma_shade": b["detect"]["segment"].get("chroma_shade", False),
    "ros.filter.localize.colour_guard_fix": b["filter"]["localize"].get("colour_guard_fix", False),
    "ros.filter.localize.min_confirmed": b["filter"]["localize"].get("min_confirmed"),
    "ros.info": b["info"][-1],
    "worker_line": vision_proc.v3_arms(gd),
}, default=str))
'''


def _child(code):
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, timeout=600)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    if r.returncode != 0 or not lines:
        return {"error": "child exit %d: %s" % (r.returncode, (r.stderr.strip().splitlines() or ["?"])[-1])}
    return json.loads(lines[-1])


def run(argv, deep=False):
    paths = [HERE, os.path.join(REPO, "flight_client"), os.path.join(HERE, "msp")]
    out = _child(CHILD % dict(paths=paths, argv=list(argv), keys=list(dp.ARM_KEYS)))
    if deep and "export" in out:
        out["deep"] = _child(WORKER % dict(paths=paths, rows=out["export"], ros=os.path.join(REPO, "tools", "ros2")))
    return out


def preset_applied(out, what):
    p = out.get("params", {})
    bad = {k: p.get(k) for k, v in PRESET.items()
           if not (p.get(k, {}).get("value") == v and p.get(k, {}).get("source") == LABEL)}
    chk(not bad, what + ": every preset parameter at its value, source %r" % LABEL, bad or "")
    rows = out.get("rows", {})
    bad = {k: rows.get(k) for k, v in PRESET.items() if rows.get(k) != [v, LABEL]}
    chk(not bad, what + ": ... and in the worker's rows (what vision_proc applies first)", bad or "")


def main():
    print("--- 1. --gate-detector V3: the base mode V1pV2 plus the preset")
    o = run(BASE + ["--gate-detector", "V3"])
    chk("error" not in o, "parses", o.get("error", ""))
    chk(o.get("gate_detector") == "V3" and o.get("mode") == "V1pV2",
        "a.gate_detector V3, a.gate_detector_mode V1pV2", (o.get("gate_detector"), o.get("mode")))
    chk(o.get("rows", {}).get("GATE_DETECTOR_MODE") == ["V1pV2", "derived: --gate-detector V3"],
        "the worker's GATE_DETECTOR_MODE is V1pV2 (the mode the detector knows), labelled V3",
        o.get("rows", {}).get("GATE_DETECTOR_MODE"))
    p = o.get("params", {})
    chk(p.get("DET_CORNERS_V2", {}).get("value") is True and p.get("DET_V2_NATIVE", {}).get("value") is True,
        "v2 on, in C++")
    preset_applied(o, "V3")
    want = ("detector V3 = V1pV2 + DET_V3_SEG_CHROMA on, DET_V3_FILTER_COLOUR_GUARD_FIX on, DET_MERGE_IOU 0.6, "
            "DET_V2_FILTER_MIN_CONFIRMED 3, DET_V3_PARTIAL_DIM on, DET_V3_PARTIAL_DIM_GROW 0.1, "
            "DET_V3_PARTIAL_DIM_MAX_OFF_DEG 30, DET_V3_LOOSE_FIT_YIELDS on, DET_V3_LOOSE_FIT_PX 4, "
            "DET_V3_PARTIAL_UPRIGHT on, DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG 10, DET_V3_SUBSET_CENTRE on, DET_V3_SUBSET_CENTRE_MAX_SHEAR 0.4, "
            "DET_V3_SUBSET_CENTRE_MAX_STRETCH 1.4, DET_V3_FAR_RED_HOLE_MAX 40, DET_V3_UNREFINED_WITHHOLD on, "
            "DET_V3_PARTIAL_EDGE_ENDS on, "
            "DET_V3_PARTIAL_EDGE_ENDS_MAX 0.1, DET_V3_PARTIAL_RANGE_CONDITIONING on, "
            "DET_V3_PARTIAL_RANGE_LINE_END_PX 1, DET_V3_PARTIAL_RANGE_SIGMA_MAX 0.05, DET_V3_EXPOSURE_NORM on, "
            "DET_V3_EXPOSURE_NORM_MODE 'local', DET_V3_EXPOSURE_NORM_REF 80, DET_V3_EXPOSURE_NORM_SIGMA_PX 60, "
            "DET_V3_EXPOSURE_NORM_ABOVE 185, DET_V3_EXPOSURE_NORM_BELOW 128, DET_V3_WARM_FALLBACK on, "
            "DET_V3_NF_CORNER_OUTER_WITHHOLD on")
    chk(o.get("arms_line") == want, "PREFLIGHT's arms line, exactly",
        "\n     got  %s\n     want %s" % (o.get("arms_line"), want))

    print("--- 2. no flag (V1pV2): every V3 parameter at params.yaml's default")
    o = run(BASE)
    chk("error" not in o and o.get("gate_detector") == "V1pV2" and o.get("mode") == "V1pV2", "V1pV2",
        o.get("error", (o.get("gate_detector"), o.get("mode"))))
    dflt = {"DET_V3_SEG_CHROMA": False, "DET_V3_FILTER_COLOUR_GUARD_FIX": False, "DET_MERGE_IOU": 0.5,
            "DET_V2_FILTER_MIN_CONFIRMED": 4, "DET_V3_PARTIAL_DIM": False, "DET_V3_LOOSE_FIT_YIELDS": False,
            "DET_V3_PARTIAL_UPRIGHT": False, "DET_V3_SUBSET_CENTRE": False, "DET_V3_PARTIAL_EDGE_ENDS": False,
            "DET_V3_PARTIAL_RANGE_CONDITIONING": False}
    p = o.get("params", {})
    bad = {k: p.get(k) for k, v in dflt.items()
           if not (p.get(k, {}).get("value") == v and p.get(k, {}).get("source") == "flight_client/params.yaml")}
    chk(not bad, "chroma off, guard fix off, merge IoU 0.5, min confirmed 4, dim partial off, loose-fit yield, "
                 "levelled partial, clipped-gate centre and partial edge ends off, all from the file",
        bad or "")
    chk(not any(k in o.get("rows", {}) for k in PRESET), "none of them in the worker's rows (nothing layered)",
        [k for k in PRESET if k in o.get("rows", {})])
    chk(o.get("arms_line") is None, "no arms line under V1pV2 at the defaults (0185's record unchanged)",
        o.get("arms_line"))
    with tempfile.TemporaryDirectory() as td:
        att = os.path.join(td, "v1pv2_merge.yaml")
        with open(att, "w") as f:
            f.write("params:\n  DET_MERGE_IOU: 0.6\n")
        o = run(BASE + ["--run-config", att])
    want = ("detector V1pV2, V3 arms: DET_V3_SEG_CHROMA off, DET_V3_FILTER_COLOUR_GUARD_FIX off, DET_MERGE_IOU 0.6, "
            "DET_V2_FILTER_MIN_CONFIRMED 4, DET_V3_PARTIAL_DIM off")
    chk(o.get("arms_line") == want, "... but one arm moved by a yaml under V1pV2: the line, exactly",
        "\n     got  %s\n     want %s" % (o.get("arms_line"), want))

    print("--- 3. an attempt's explicit params: beat the preset, and say so")
    with tempfile.TemporaryDirectory() as td:
        att = os.path.join(td, "v3_no_chroma.yaml")
        with open(att, "w") as f:
            f.write("gate_detector: V3\nparams:\n  DET_V3_SEG_CHROMA: false\n")
        o = run(BASE + ["--run-config", att])
    chk("error" not in o and o.get("gate_detector") == "V3", "the attempt selects V3", o.get("error", ""))
    p = o.get("params", {}).get("DET_V3_SEG_CHROMA", {})
    chk(p.get("value") is False and str(p.get("source", "")).endswith("v3_no_chroma.yaml"),
        "DET_V3_SEG_CHROMA false, the source the attempt file", p)
    others = {k: v for k, v in PRESET.items() if k != "DET_V3_SEG_CHROMA"}
    pp = o.get("params", {})
    bad = {k: pp.get(k) for k, v in others.items()
           if not (pp.get(k, {}).get("value") == v and pp.get(k, {}).get("source") == LABEL)}
    chk(not bad, "the other %d still the preset's" % len(others), bad or "")
    chk("DET_V3_SEG_CHROMA off (NOT the preset's on: " in o.get("arms_line", ""), "the arms line flags it",
        o.get("arms_line"))

    print("--- 4. V3 needs the C++ v2 on the camera")
    o = run(BASE + ["--gate-detector", "V3", "--native", "off"])
    chk("chroma" in o.get("error", "") and "--native" in o.get("error", ""),
        "--native off --gate-detector V3 is refused, naming the chroma arm and --native", o.get("error", o))
    o = run(BASE + ["--gate-detector", "V3", "--native", "off", "--gate-source", "fake", "--camera", "off", "--fake"])
    chk("error" not in o, "... with the fake gate source (no detector runs) it parses", o.get("error", ""))

    print("--- 5. the parameters reach the modules (needs the native modules)")
    for name, argv, on in (("V3", BASE + ["--gate-detector", "V3"], True), ("V1pV2", BASE, False)):
        o = run(argv, deep=True)
        d = o.get("deep") or {"error": o.get("error", "the parse gave no worker rows")}
        if "skip" in d:
            print("SKIP %s: the C++ v2 module is not built here (%s)" % (name, d["skip"]))
            continue
        if "error" in d:
            chk(False, "%s: the worker's imports under these rows" % name, d["error"])
            continue
        want = {"detector_mode": "V1pV2", "MERGE_IOU": 0.6 if on else 0.5,
                "FILTER_MIN_CONFIRMED": 3 if on else 4, "localize.min_confirmed": 3 if on else 4,
                "V3_PARTIAL_DIM": on, "V3_PARTIAL_DIM_GROW": 0.1,
                "core.segment.chroma_shade": on, "core.localize.colour_guard_fix": on,
                "core.localize.min_confirmed": 3 if on else 4,
                "frame.merge_iou": 0.6 if on else 0.5, "frame.partial_dim": on, "frame.partial_dim_grow": 0.1,
                "publish.merge_iou": 0.6 if on else 0.5,
                "ros.mode": "V1pV2", "ros.frame.merge_iou": 0.6 if on else 0.5, "ros.frame.partial_dim": on,
                "ros.detect.segment.chroma_shade": on, "ros.filter.localize.colour_guard_fix": on,
                "ros.filter.localize.min_confirmed": 3 if on else 4,
                "frame.loose_fit_yields": on, "frame.loose_fit_px": 4.0, "frame.partial_upright": on,
                "publish.subset_centre": on, "ros.frame.loose_fit_yields": on, "ros.frame.partial_upright": on,
                "ros.publish.subset_centre": on, "frame.partial_edge_ends": on, "frame.partial_edge_ends_max": 0.1,
                "ros.frame.partial_edge_ends": on, "frame.partial_range_conditioning": on,
                "frame.partial_range_line_end_px": 1.0, "frame.partial_range_sigma_max": 0.05,
                "ros.frame.partial_range_conditioning": on,
                "frame.expo_norm": on, "frame.expo_norm_above": 185.0 if on else 0.0,
                "frame.expo_norm_below": 128.0 if on else 0.0, "ros.frame.expo_norm": on}
        bad = {k: (d.get(k), v) for k, v in want.items() if d.get(k) != v}
        chk(not bad, "%s: gate_detector, the C++ v2 core, the C++ frame, the publish config and the ROS bundle "
                     "hold the arms %s" % (name, "ON" if on else "OFF"), bad or "")
        wl = ("V3 arms in the modules: chroma segmentation on, colour-guard fix on, merge IoU 0.6, min confirmed 3, "
              "dim-ring partial on (grow 0.1, max off 30 deg), loose-fit yield on (4 px), levelled partial on, "
              "clipped-gate centre on, partial edge ends on (0.1 of the span), "
              "partial range conditioning on (end 1 px, bar 0.05 of the range), "
              "exposure normalisation on (local, ref 80, sigma 60 px, above 185, below 128)") if on else ""
        chk(d.get("worker_line") == wl, "%s: the worker's line, exactly%s" % (name, "" if on else " (none at the defaults)"),
            "\n     got  %s\n     want %s" % (d.get("worker_line"), wl))
        ri = str(d.get("ros.info", ""))
        chk(ri == "gate detector: " + wl if on else ri.startswith("gate detector: mode"),
            "%s: the ROS node's last info line, %s" % (name, "the same" if on else "the mode line as before"), ri)

    print()
    print("ALL PASS" if not fails else "%d FAILED: %s" % (len(fails), "; ".join(fails)))
    return 1 if fails else 0


def test_detector_presets():
    assert main() == 0, fails


if __name__ == "__main__":
    sys.exit(main())
