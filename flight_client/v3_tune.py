"""V3 sweep tunables (docs/V3_XRAY.md "Sweep harness", C-A2): the v2 detector's stage thresholds
as params.yaml keys, so tools/replay/v3_sweep.py can move one at a time with --param.

Every key here defaults to null in params.yaml, and null means "not set": the stage's own default
(the Python dataclass for a dataclass field, the C++ struct for a C++-only one) stands and the
config dict sent to the C++ is byte-for-byte what it was. So with every DET_V3_T_* null the
detector is bit-identical to before (run.py check gollum_0185 SAME is the proof).

What a set key reaches: the NATIVE v2 path's config (gate_v2_native.config: the C++ core the
board and the replay run), and for the localize stage also gate_detector.localize_config (the
Python LocalizeFilter). It does NOT reach the frozen Python reference modules' own defaults.

FROZEN, never tunables here: LOC_MAX_RANGE_M (18), the geometric constants (inner_m, outer_m,
concentric_k, the gate's 1.4986 / 2.69875 m), and the rule booleans (refine, derive_missing_square,
require_facing, require_verdict_gate, dedup, the colour-test switch).

The flight path's own knobs that the sweep also moves are ALREADY params.yaml keys and are listed
in EXISTING (the filter's DET_V2_FILTER_*, the merge's DET_MERGE_IOU / DET_MERGEGUARD_ASPECT /
DET_V2_MAX_SIGHTINGS / DET_V2_MAX_BEARING); they are not duplicated here.
"""
import dataclasses

import params

# (params.yaml key, stage, field, type, default). stage: mask | segment | corners | verdict |
# localize. `cpp` True: a C++-only field (gate_v2_core.hpp), sent as an extra dict key the C++
# reads only when present (config_load_v2.hpp `has`). The default is the stage's own, recorded
# so the sweep knows its centre point; test_v3_tune.py checks it against the dataclass / header.
TUNABLES = (
    # mask (gate_v2_native.mask_config: v2's strong mask only; the classical keeps its own)
    ("DET_V3_T_MASK_RED_DOM_MARGIN", "mask", "red_dom_margin", int, 30, True),
    ("DET_V3_T_MASK_RED_DOM_MIN_R", "mask", "red_dom_min_r", int, 45, True),
    ("DET_V3_T_MASK_CHROMA_MIN", "mask", "chroma_min", float, 0.35, True),
    # segment (gate_segment_v2.SegmentConfig)
    ("DET_V3_T_SEG_MIN_AREA_PX", "segment", "min_area_px", float, 100.0, False),
    ("DET_V3_T_SEG_HYST_DOM_MARGIN", "segment", "hyst_dom_margin", int, 10, False),
    ("DET_V3_T_SEG_HYST_MIN_R", "segment", "hyst_min_r", int, 80, False),
    ("DET_V3_T_SEG_HYST_CHROMA_MIN", "segment", "hyst_chroma_min", float, 0.10, False),
    ("DET_V3_T_SEG_OPENING_MIN_FRAC", "segment", "opening_min_frac", float, 0.05, False),
    ("DET_V3_T_SEG_OPENING_CENTRE_TOL", "segment", "opening_centre_tol", float, 0.15, False),
    ("DET_V3_T_SEG_BAND_TOL", "segment", "band_tol", float, 0.25, False),
    ("DET_V3_T_SEG_ANNULUS_MIN_FILL", "segment", "opening_annulus_min_fill", float, 0.5, False),
    ("DET_V3_T_SEG_MAX_ASPECT_WITH_HOLE", "segment", "max_aspect_with_hole", float, 8.0, False),
    ("DET_V3_T_SEG_SIGNAGE_MIN_SOLIDITY", "segment", "signage_min_solidity", float, 0.65, False),
    # corners (gate_corners_v2.CornerConfig; ref_* are CornerConfig's C++-only refiner constants)
    ("DET_V3_T_COR_LINE_MIN_RUN_PX", "corners", "line_min_run_px", float, 12.0, False),
    ("DET_V3_T_COR_LINE_EPS_PX", "corners", "line_eps_px", float, 3.0, False),
    ("DET_V3_T_COR_REFINE_MAX_SHIFT_FRAC", "corners", "refine_max_shift_frac", float, 0.04, False),
    ("DET_V3_T_COR_TRUSTED_REPROJ_PX", "corners", "trusted_reproj_px", float, 4.0, False),
    ("DET_V3_T_COR_DEMOTE_REPROJ_PX", "corners", "demote_reproj_px", float, 3.0, False),
    ("DET_V3_T_REF_HALF_W_PX", "corners", "ref_half_w_px", float, 8.0, True),
    ("DET_V3_T_REF_HALF_W_FRAC", "corners", "ref_half_w_frac", float, 0.02, True),
    ("DET_V3_T_REF_HALF_W_MAX", "corners", "ref_half_w_max", float, 24.0, True),
    ("DET_V3_T_REF_MIN_CONTRAST", "corners", "ref_min_contrast", float, 25.0, True),
    ("DET_V3_T_REF_MIN_PTS", "corners", "ref_min_pts", int, 8, True),
    ("DET_V3_T_REF_RESID_PX", "corners", "ref_resid_px", float, 1.5, True),
    ("DET_V3_T_REF_SAMPLES", "corners", "ref_samples", int, 32, True),
    # verdict (gate_verdict_v2.VerdictConfig)
    ("DET_V3_T_VER_HOLE_FRAC_LO", "verdict", "hole_frac_lo", float, 0.10, False),
    ("DET_V3_T_VER_HOLE_FRAC_HI", "verdict", "hole_frac_hi", float, 0.55, False),
    ("DET_V3_T_VER_RING_FILL_LO", "verdict", "ring_fill_lo", float, 0.70, False),
    ("DET_V3_T_VER_RING_FILL_HI", "verdict", "ring_fill_hi", float, 1.60, False),
    ("DET_V3_T_VER_REPROJ_TRUSTED_PX", "verdict", "reproj_trusted_px", float, 4.0, False),
    ("DET_V3_T_VER_REPROJ_REJECT_PX", "verdict", "reproj_reject_px", float, 6.0, False),
    ("DET_V3_T_VER_SCORE_GATE", "verdict", "score_gate", float, 0.75, False),
    ("DET_V3_T_VER_SCORE_REJECT", "verdict", "score_reject", float, 0.25, False),
    ("DET_V3_T_VER_RED_RING_MIN", "verdict", "red_ring_min", float, 30.0, False),
    ("DET_V3_T_VER_RANGE_REL_GATE", "verdict", "range_rel_gate", float, 0.25, False),
    # verdict, C++-only (gate_v2_core.hpp VerdictConfig), the venue colour fix (2026-12-07): the ring law's per-pixel red
    # margin (-1 = ext_bg_red_dom, as flown) and its share; ext_bg_red_dom itself is the exterior-band printed_on_red level
    ("DET_V3_T_VER_RING_RED_DOM", "verdict", "ring_red_dom", float, -1.0, True),
    ("DET_V3_T_VER_RING_RED_FRAC_MIN", "verdict", "ring_red_frac_min", float, 0.60, True),
    ("DET_V3_T_VER_EXT_BG_RED_DOM", "verdict", "ext_bg_red_dom", float, 30.0, True),
    # verdict, C++-only, the relative ring bar (2026-12-08, Brian's frodo-ml f631e22 rule): ring_red_rel > 0 counts a ring pixel
    # red at dominance >= max(ring_red_rel * the ring's mean max(B,G,R), ring_red_rel_floor); 0 = off, as flown
    ("DET_V3_T_VER_RING_RED_REL", "verdict", "ring_red_rel", float, 0.0, True),
    ("DET_V3_T_VER_RING_RED_REL_FLOOR", "verdict", "ring_red_rel_floor", float, 8.0, True),
    # localize (gate_localize_filter_v2.LocalizeConfig; the rest are DET_V2_FILTER_* keys)
    ("DET_V3_T_LOC_SIZE_AGREE_FRAC", "localize", "size_agree_frac", float, 0.25, False),
    ("DET_V3_T_LOC_RANGE_RATIO", "localize", "range_ratio", float, 1.25, False),
    ("DET_V3_T_LOC_STRONG_FIT_PX", "localize", "strong_fit_px", float, 1.5, False),
)

# The flight path's existing keys the sweep moves too: (key, stage, type), defaults from params.yaml.
EXISTING = (
    ("DET_V2_FILTER_REPROJ_SIGMA_PX", "localize", float),
    ("DET_V2_FILTER_REPROJ_K", "localize", float),
    ("DET_V2_FILTER_REPROJ_ALPHA", "localize", float),
    ("DET_V2_FILTER_NORMAL_TILT", "localize", float),
    ("DET_V2_FILTER_MIN_CONFIRMED", "localize", int),
    ("DET_V2_FILTER_MIN_HITS", "localize", int),
    ("DET_MERGE_IOU", "merge", float),
    ("DET_MERGEGUARD_ASPECT", "merge", float),
    ("DET_V2_MAX_SIGHTINGS", "merge", int),
    ("DET_V2_MAX_BEARING", "merge", int),
)

STAGES = ("mask", "segment", "corners", "verdict", "localize")
FROZEN = ("LOC_MAX_RANGE_M", "inner_m", "outer_m", "concentric_k", "refine", "derive_missing_square",
          "require_facing", "require_verdict_gate", "dedup", "DET_V2_FILTER_CENTRE_RED")


def _set(stage, cpp):
    """{field: value} of the SET keys of one stage (cpp: C++-only fields, else dataclass ones)."""
    out = {}
    for key, st, field, conv, _d, is_cpp in TUNABLES:
        if st != stage or is_cpp != cpp:
            continue
        v = params.get(key, live=True)
        if v is not None:
            out[field] = conv(v)
    return out


def apply(stage, cfg):
    """`cfg` (a stage's dataclass) with the set dataclass-field keys of `stage` replaced; `cfg`
    itself when none is set (the same object, so nothing downstream can tell)."""
    d = _set(stage, False)
    return dataclasses.replace(cfg, **d) if d else cfg


def cpp_extra(stage):
    """The set C++-only keys of `stage`, as extra config-dict entries ({} when none is set)."""
    d = _set(stage, True)
    if stage == "corners" and params.get("DET_V3_REFINE_LINEAR", live=True):
        d["refine_linear"] = True
    return d


def active():
    """Every set DET_V3_T_* key (and DET_V3_REFINE_LINEAR), as a sorted tuple: the core cache key."""
    out = [(k, params.get(k, live=True)) for k, *_ in TUNABLES]
    out.append(("DET_V3_REFINE_LINEAR", bool(params.get("DET_V3_REFINE_LINEAR", live=True))))
    return tuple(sorted((k, v) for k, v in out if v not in (None, False)))
