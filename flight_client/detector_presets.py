"""Named detector presets: a --gate-detector name that is a base mode PLUS parameter values.

    --gate-detector V3        = V1pV2 (the mode 0185 flew) + the V3 candidate's arms below
    --gate-detector V1pV2     = V1pV2, every V3 arm at its params.yaml default (off)

A preset is not a new code path. The detector's worker, gate_hold, observe_all, the C++ frame and
the ROS node all see the base mode (GATE_DETECTOR_MODE V1pV2) and the parameters, exactly as they
would from a run yaml's `params:` block; seqlib.args._derive_params applies the preset's values with
params.setdefault under the label `derived: --gate-detector V3`, so

  * an explicit layer still wins: `DET_V3_SEG_CHROMA: false` in an attempt's `params:` turns that one
    arm off under V3 (the owner's option (c) of docs/V3_CANDIDATE.md section 2), and the run's
    meta.json `params_snapshot` names the file that did it;
  * every value reaches meta.json with its source, PREFLIGHT prints the arms (arms_line), and the
    detector's worker prints them again from the modules it loaded (vision_proc._screens).

ONE copy of the candidate: runs/candidates/v3.yaml is now just `gate_detector: V3`, and the
measurement behind each value is docs/V3_CANDIDATE.md (sections 1, 2, 6, 10, 11).

stdlib only (no numpy, no yaml): seqlib.args imports it before any flight module, and a laptop
python without the aigp env can read NAMES.
"""

# name -> (base mode, {param: value}, one line for --help and the console)
PRESETS = {
    "V3": (
        "V1pV2",
        {
            # The shaded ring: a second, chroma-test segmentation (C++ only: segment_v2.cpp
            # SegmentConfig::chroma_*; the pure-Python v2 segmenter has no such stage) whose
            # candidates are ADDED after the flown ones and published only where no flown v2
            # sighting covers the blob (DET_V3_CHROMA_SAME_BLOB_IOU 0.5). Its cheap gate (0.6),
            # changed-components restriction and per-frame cap (3) are gate_v2_core.hpp's defaults.
            # Laptop cost x1.15-1.18 det_ms (docs/V3_CANDIDATE.md section 2).
            "DET_V3_SEG_CHROMA": True,
            # The C++ localize filter skips its colour block when all four colour thresholds are
            # neutralised (the flown configuration), as the Python filter always has (filter_v2.cpp).
            "DET_V3_FILTER_COLOUR_GUARD_FIX": True,
            # The label sweep's two stage-2 keys (section 6). They stay only together with
            # DET_V3_PARTIAL_DIM: without it MERGE_IOU 0.6 costs 0185~inA its chroma rescue.
            "DET_MERGE_IOU": 0.6,
            "DET_V2_FILTER_MIN_CONFIRMED": 3,
            # The partial fit's second chance on a dim ring (section 11), with its two guards pinned
            # at the values measured (they are also params.yaml's defaults; pinned so a change of
            # default cannot change V3 without a word).
            "DET_V3_PARTIAL_DIM": True,
            "DET_V3_PARTIAL_DIM_GROW": 0.10,
            "DET_V3_PARTIAL_DIM_MAX_OFF_DEG": 30.0,
            # The rendered racing line's bad fits (section 13): a loose classical corner fit yields its
            # blob to v2's trusted one (bar pinned at v2's own trust bar), the partial's vertical from the
            # attitude under --gate-upright level, a clipped gate's centre from its shape, and no partial
            # fit whose horizontal edge runs past a member (bar pinned at 3x 0185's most).
            "DET_V3_LOOSE_FIT_YIELDS": True,
            "DET_V3_LOOSE_FIT_PX": 4.0,
            "DET_V3_PARTIAL_UPRIGHT": True,
            # ...and under the body test, the partial's own normal against the level attitude (the ESKF's, handed to V3
            # beside the frame): leaning past 10 deg, its lines are not an upright gate's edges -> bearing only (frame_v2.cpp)
            "DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG": 10.0,
            "DET_V3_SUBSET_CENTRE": True,
            # ...and not at all when its three or more corners fix an affine no upright square can show (axes further
            # from perpendicular than |cos| 0.4): one corner is misplaced and the centre moves with it (publish_v2.cpp)
            "DET_V3_SUBSET_CENTRE_MAX_SHEAR": 0.4,
            # ...nor when they draw the gate's horizontal axis more than 1.4 times its vertical one: an outer corner
            # placed across the gate, which the shear cannot show (publish_v2.cpp)
            "DET_V3_SUBSET_CENTRE_MAX_STRETCH": 1.4,
            "DET_V3_PARTIAL_EDGE_ENDS": True,
            "DET_V3_PARTIAL_EDGE_ENDS_MAX": 0.10,
            # An ill-conditioned partial range goes out bearing-only: the fitted lines' own error (1 sigma at
            # each line end) carried through the solve, the sighting demoted past the bar (section 14). The
            # two numbers are pinned here so a change of default cannot change V3 without a word.
            "DET_V3_PARTIAL_RANGE_CONDITIONING": True,
            "DET_V3_PARTIAL_RANGE_LINE_END_PX": 1.0,
            "DET_V3_PARTIAL_RANGE_SIGMA_MAX": 0.05,
            # A frame brighter than 0185 anywhere is scaled down where it is bright, before every stage, so the
            # absolute colour thresholds scale with the light (docs/V3_EXPOSURE.md). The trigger, 185 on the
            # smoothed brightness map, sits over 0185's brightest frame (175): 0185 itself is never touched.
            "DET_V3_EXPOSURE_NORM": True,
            "DET_V3_EXPOSURE_NORM_MODE": "local",
            "DET_V3_EXPOSURE_NORM_REF": 80.0,
            "DET_V3_EXPOSURE_NORM_SIGMA_PX": 60.0,
            "DET_V3_EXPOSURE_NORM_ABOVE": 185.0,
            # ...and not on a frame bright all over (mean brightness 128 or more): there the scaling found few gates
            # and most of its new sightings were wrong (docs/V3_EXPOSURE.md section 6)
            "DET_V3_EXPOSURE_NORM_BELOW": 128.0,
            # A frame with clipped rings is retried recoloured (warm -> red); outer-edge fits are never taken from it.
            # One wrong frame more on one variant, +48 accurate at 10-16 ms (docs/V3_EXPOSURE.md section 7)
            "DET_V3_WARM_FALLBACK": True,
            # The near-field 'corner-outer' bearing is not published: 10 deg off at the median and one in five on the
            # wrong gate on the closed-loop Gazebo flights (gate_detector.nf_corner_outer_withheld)
            "DET_V3_NF_CORNER_OUTER_WITHHOLD": True,
            # A classical fit past the far bound whose opening is solid red is not published: v2's solid_red reject
            # (red_hole_junk 40) asked of the classical far rows (frame_v2.cpp)
            "DET_V3_FAR_RED_HOLE_MAX": 40.0,
            # A classical border fit the edge refinement could not take (hsv+solvepnp: the mask hull's corners) is not
            # published; a v2 sighting of its blob goes out in its place (frame_v2.cpp)
            "DET_V3_UNREFINED_WITHHOLD": True,
        },
        "V1pV2 plus the V3 candidate's arms: the chroma segmentation, the colour-guard fix, "
        "merge IoU 0.6, min confirmed 3, the dim-ring partial, the loose-fit yield, the levelled partial, "
        "the clipped-gate centre, the partial's edge-ends check, the partial's range conditioning, the exposure normalisation, the warm fallback, the near-field corner-outer withheld, the inconsistent clipped-gate corner sets, the solid-red far fits and the unrefined border fits withheld (docs/V3_CANDIDATE.md, docs/V3_EXPOSURE.md)",
    ),
}

# V3_LEVEL = V3 + the two gravity arms (docs/V3_CANDIDATE.md section 16). They solve a gate's pose from three confirmed corners and
# the frame's vertical, which exists only under --gate-upright level: seqlib.args refuses the preset without it (REQUIRES),
# because under `body` the arms would silently do nothing. PRESETS["V3"] is unchanged.
GRAVITY_ARMS = {
    "DET_V3_GRAVITY_POSE": True,
    "DET_V3_GRAVITY_REPROJ_PX": 2.5,
    "DET_V3_GRAVITY_DROP_ONE": True,
    "DET_V3_GRAVITY_DROP_FACTOR": 3.0,
}
PRESETS = dict(PRESETS, V3_LEVEL=(
    "V1pV2", dict(PRESETS["V3"][1], **GRAVITY_ARMS),
    "V3 plus the two gravity arms (the pose from three confirmed corners and the frame's vertical; one wrong corner of four "
    "dropped); needs --gate-upright level"))
# preset -> {the parsed option: the value it must have}; checked at parse time (seqlib.args, so PREFLIGHT and the replay's
# build_detector), the message names the option
REQUIRES = {"V3_LEVEL": {"gate_upright": "level"}}

NAMES = tuple(PRESETS)

# PRESETS must be exactly the declared preset names, each over a declared mode: a preset added here
# without its name in aigp.registry (or the other way round) fails at import, on the pad
from aigp.registry import DETECTOR_MODE_NAMES as _MODES, DETECTOR_PRESET_NAMES as _DECLARED   # noqa: E402
if NAMES != tuple(_DECLARED) or any(p[0] not in _MODES for p in PRESETS.values()):
    raise ImportError("detector_presets.PRESETS %r against aigp.registry.DETECTOR_PRESET_NAMES %r (bases %r, "
                      "modes %r): declare a preset in both" % (NAMES, tuple(_DECLARED),
                                                               [p[0] for p in PRESETS.values()], _MODES))

# What arms_line reports for EVERY v2 run (V1pV2 too), so the console says which are on.
ARM_KEYS = ("DET_V3_SEG_CHROMA", "DET_V3_FILTER_COLOUR_GUARD_FIX", "DET_MERGE_IOU",
            "DET_V2_FILTER_MIN_CONFIRMED", "DET_V3_PARTIAL_DIM", "DET_V3_PARTIAL_DIM_GROW",
            "DET_V3_PARTIAL_DIM_MAX_OFF_DEG",
            "DET_V3_LOOSE_FIT_YIELDS", "DET_V3_LOOSE_FIT_PX", "DET_V3_PARTIAL_UPRIGHT", "DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG",
            "DET_V3_SUBSET_CENTRE",
            "DET_V3_SUBSET_CENTRE_MAX_SHEAR", "DET_V3_SUBSET_CENTRE_MAX_STRETCH", "DET_V3_FAR_RED_HOLE_MAX",
            "DET_V3_UNREFINED_WITHHOLD",
            "DET_V3_PARTIAL_EDGE_ENDS", "DET_V3_PARTIAL_EDGE_ENDS_MAX",
            "DET_V3_PARTIAL_RANGE_CONDITIONING", "DET_V3_PARTIAL_RANGE_LINE_END_PX", "DET_V3_PARTIAL_RANGE_SIGMA_MAX",
            "DET_V3_EXPOSURE_NORM", "DET_V3_EXPOSURE_NORM_MODE", "DET_V3_EXPOSURE_NORM_REF",
            "DET_V3_EXPOSURE_NORM_SIGMA_PX", "DET_V3_EXPOSURE_NORM_ABOVE", "DET_V3_EXPOSURE_NORM_BELOW",
            "DET_V3_WARM_FALLBACK", "DET_V3_NF_CORNER_OUTER_WITHHOLD", "DET_V3_GRAVITY_POSE", "DET_V3_GRAVITY_REPROJ_PX", "DET_V3_GRAVITY_DROP_ONE", "DET_V3_GRAVITY_DROP_FACTOR",
            # the arms that exist and are NOT in the candidate: printed only when something turned one on
            "DET_V3_NF_PAD_SUPPRESS", "DET_V3_UNION_ARMS", "DET_V3_CREF_CHROMA_CANDS", "DET_V3_CREF_FALLBACK",
            "DET_V3_XR_ENABLE", "DET_V3_REFINE_LINEAR",
            "DET_V3_STACKED_RIGID", "DET_NET_STACKED_RIGID")

# always printed (the candidate's first five arms), and the arms' guards (printed under a preset only)
CORE_KEYS = ARM_KEYS[:5]
GUARD_KEYS = ("DET_V3_PARTIAL_DIM_GROW", "DET_V3_PARTIAL_DIM_MAX_OFF_DEG", "DET_V3_LOOSE_FIT_PX",
              "DET_V3_PARTIAL_EDGE_ENDS_MAX", "DET_V3_PARTIAL_RANGE_LINE_END_PX", "DET_V3_PARTIAL_RANGE_SIGMA_MAX",
              "DET_V3_GRAVITY_REPROJ_PX", "DET_V3_GRAVITY_DROP_FACTOR", "DET_V3_EXPOSURE_NORM_MODE",
              "DET_V3_EXPOSURE_NORM_REF", "DET_V3_EXPOSURE_NORM_SIGMA_PX", "DET_V3_EXPOSURE_NORM_ABOVE",
              "DET_V3_EXPOSURE_NORM_BELOW")

SOURCE_PREFIX = "derived: --gate-detector "


def base_mode(name):
    """The mode a --gate-detector name runs: a preset's base, else the name itself."""
    p = PRESETS.get(name)
    return p[0] if p is not None else name


def preset_params(name):
    """{param: value} of a preset, {} for a plain mode."""
    p = PRESETS.get(name)
    return dict(p[1]) if p is not None else {}


def requirement_error(name, a):
    """None, or why preset `name` cannot run with these parsed options `a` (REQUIRES)."""
    for opt, want in REQUIRES.get(name, {}).items():
        have = getattr(a, opt, None)
        if have != want:
            return ("--gate-detector %s needs --%s %s (have %s): its arms use the frame's vertical, which exists only "
                    "there, and would silently do nothing" % (name, opt.replace("_", "-"), want, have))
    return None


def label(name):
    """The params source label a preset's values carry (meta.json params_snapshot)."""
    return SOURCE_PREFIX + name


def _fmt(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return "%g" % v
    if isinstance(v, str):
        return repr(v)
    return str(v)


def arms_moved(get, default):
    """The ARM_KEYS whose value is not params.yaml's default (`default(key)` = params.default)."""
    out = []
    for k in ARM_KEYS:
        try:
            if get(k) != default(k):
                out.append(k)
        except Exception:                         # noqa: BLE001  a tree without the key
            pass
    return out


def arms_line(name, get, source_of=None, default=None):
    """One console line: which detector, and the value of every V3 arm as THIS process holds it;
    None when there is nothing to say -- a plain mode (V1pV2) with every arm at params.yaml's
    default (`default` = params.default), so a V1pV2 run's record is the one it always was
    (tools/replay/run.py check gollum_0185 stays SAME).

    `get(key)` reads a parameter (params.get(key, live=True)); `source_of(key)` its source label
    (params.snapshot()[key]['source']), used to flag a value an explicit layer set against the preset.
    The off-by-default arms that are not in the candidate are listed only when one is on."""
    if name not in PRESETS and default is not None and not arms_moved(get, default):
        return None
    want = preset_params(name)
    parts, extra = [], []
    for k in ARM_KEYS:
        try:
            v = get(k)
        except Exception:                         # noqa: BLE001  a tree without the key
            continue
        txt = "%s %s" % (k, _fmt(v))
        if k in want and v != want[k]:
            src = source_of(k) if source_of is not None else "?"
            txt += " (NOT the preset's %s: %s)" % (_fmt(want[k]), src)
        if k in want or k in CORE_KEYS:
            parts.append(txt)
        elif k not in GUARD_KEYS and v not in (False, "", None):
            extra.append(txt)
    head = ("detector %s = %s +" % (name, base_mode(name)) if name in PRESETS
            else "detector %s, V3 arms:" % name)
    return " ".join([head, ", ".join(parts)] + (["; ALSO ON: " + ", ".join(extra)] if extra else []))
