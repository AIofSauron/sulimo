"""The hardened gate path (v2) in C++ (native/detector_v2, module _gate_v2_native), behind
the Python API it replaces.

DET_V2_NATIVE=1 (default 0) makes `gate_corners_v2.detect_gates_v2`, `gate_verdict_v2.judge_all`
and `gate_localize_filter_v2.LocalizeFilter` the native ones, so `tools/replay/v2_quicklook.py`,
`tools/replay/corner_recall.py` and `gate_detector.detect_and_observe_v2` run unchanged. With
DET_V2_NATIVE unset nothing here is imported and the three modules are exactly what they were.

What is native: `gate_segment_v2.segment_gates` (the strong mask, the hysteresis mask, the
RETR_CCOMP components, the opening tests, `cut_openings`, `split_component`, the merged-junk
band-limit, the signage rule, the nested-gate carve-out), `gate_corners_v2.extract_corners`
(the three coarse quads refined before ranking, IPPE_SQUARE with LM polish and the DLT
fallback, the free-boundary line method, the per-corner edge refiner, the concentric
derivation, the subset PnP with leave-one-out demotion), `gate_verdict_v2.judge`/`judge_all`
and `gate_localize_filter_v2.passes_static`/`LocalizeFilter.update`. What stays Python:
building the dataclasses (real ones, from the modules themselves) from the tuples the C++
returns.

The outputs are the Python reference's, not approximations of them: every threshold is read
from the Python config objects when a core is built (so Python stays the one source of truth
-- a renamed or added field raises here instead of silently keeping a C++ default), the C++
calls the same OpenCV functions in the same order, and the numpy arithmetic is reproduced in
numpy's order (native/detector/npcompat.hpp). tools/native/check_gate_v2.py checks it frame
by frame on a recorded run.

The binding is deliberately minimal -- it exists to prove parity, not to be an API: the module
exposes only those three entry points and the profiling counters, and the drone's pure-C++
stack links native/detector_v2/gate_v2_core.hpp directly, with no Python anywhere. A call that
asks for the `debug` dict falls back to the Python function (the debug dict is not ported).
`LOC_MAX_RANGE_M` is read by gate_localize_filter_v2 at import, on the Python side, as before.

The strong mask is NOT re-ported here: native/detector_v2 links native/detector/detect.cpp and
calls the classical port's `_red_gate_mask`, so the two paths cannot drift.
"""
import dataclasses
import io
import os
import re

import numpy as np

import params

DET_V2_NATIVE = params.get("DET_V2_NATIVE")

# The fields the C++ Config structs read, by name. A field added to a Python dataclass and not
# to gate_v2_core.hpp is a silent divergence, so it is a hard error instead (see _fields).
_SEG_FIELDS = (
    "border_margin_px", "min_area_px", "hyst_dom_margin", "hyst_min_r", "hyst_chroma_min",
    "lowfill_close_px", "opening_min_frac", "secondary_opening_min_frac", "opening_centre_tol",
    "opening_resolvable_side_px", "concentric_k", "band_tol", "signage_aspect_no_hole",
    "signage_min_solidity", "max_aspect_with_hole", "hyst_low_fill", "min_aspect",
    "opening_annulus_min_fill", "opening_halo_max_red", "opening_halo_start",
    "opening_halo_width", "nested_gap_start", "nested_gap_end", "nested_gap_max_red",
    "clipped_centre_tol_mult", "junk_keep_dilate_frac", "junk_min_excess_px")
_CORNER_FIELDS = (
    "inner_m", "outer_m", "border_margin_px", "min_quad_area_px", "line_min_run_px",
    "line_eps_px", "refine", "refine_arm_frac", "refine_max_shift_frac", "trusted_reproj_px",
    "demote_reproj_px", "max_normal_tilt_z", "derive_missing_square", "gravity_pose", "gravity_reproj_px",
    "gravity_drop_one", "gravity_drop_factor")
_VERDICT_FIELDS = (
    "min_range_m", "max_range_m", "require_facing", "pose_credible_reproj_px", "hole_frac_lo",
    "hole_frac_hi", "hole_frac_good_lo", "hole_frac_good_hi", "ring_fill_lo", "ring_fill_hi",
    "ring_fill_absurd", "range_rel_gate", "range_rel_absurd", "range_rel_reject",
    "reproj_trusted_px", "reproj_reject_px", "n_pts_trusted", "aspect_no_hole",
    "aspect_evidence", "aspect_with_hole_max", "red_hole_max", "red_hole_junk", "red_hole_good",
    "red_ring_min", "red_ring_good", "red_margin_gate", "red_sample_min_px",
    "airframe_min_area_px", "airframe_border_px", "big_no_hole_uncertain_area_px",
    "min_est_side_px", "clipped_gate_min_area_px", "clipped_gate_min_corners", "score_gate",
    "score_reject")
_LOC_FIELDS = (
    "range_min_m", "range_max_m", "max_reproj_px", "multi_fit_pts", "multi_fit_px",
    "reproj_side_frac", "max_normal_tilt", "min_confirmed", "strong_fit_pts", "strong_fit_px",
    "size_agree_frac", "outer_m", "inner_m", "min_hits", "window", "dedup", "match_frac",
    "range_ratio", "require_verdict_gate", "hole_red_max", "ring_red_min", "red_margin_min",
    "hole_clear_min", "red_px_dom", "hole_shrink")

_PY = {}          # the Python callables install() replaced, by name


# ---------------------------------------------------------------------------------------
# The DEFAULT VALUES check (2026-09-20).
#
# `_fields` below has always asserted that the Python dataclass and the C++ struct carry the
# same field NAMES, and never that they carry the same VALUES. That is what let a 3.0 px
# `trusted_reproj_px` sit silently under a 2.0 px Python config on Gollum's board: the tree
# that flew on 2026-09-19 was a MIXED one -- gate_detector.py from one line of commits and
# gate_corners_v2.py / gate_v2_core.hpp / _gate_v2_native.so from another -- and nothing
# anywhere said so. Seven flights are unusable for it
# (tools/replay/reports/v2_flights_2026-09-19/board_vs_checkout.md H0, and item 3 of its
# list of what to do).
#
# WHAT IT COMPARES, and the limit of it. The C++ side is read from
# `native/detector_v2/gate_v2_core.hpp` -- the struct defaults in the SAME TREE as the .so.
# That catches a mixed tree, which is the failure that happened. It does NOT catch a STALE
# .so built from a different header, because the compiled defaults are not exported by the
# module (only `speed_defaults()` is) and adding an accessor is a C++ change. The covering
# mechanism for that one is the .so's own sha256 and mtime, recorded in every run's
# meta.json by onboard/start_sequence.provenance() -- so the two changes are a pair.
#
# The header is not on a board that deploys flight_client alone. Then the answer is
# "unchecked", said out loud once and readable from `defaults_checked()`, never silence.
_HPP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "native", "detector_v2", "gate_v2_core.hpp")
_HPP_RE = re.compile(r"^\s{4}(?:double|float|int|bool|std::size_t)\s+([A-Za-z_][A-Za-z_0-9]*)"
                     r"\s*=\s*([^;]+);")
_STRUCT_RE = re.compile(r"^struct\s+([A-Za-z_][A-Za-z_0-9]*)\s*\{")
# Fields whose PYTHON default is a parameter (params.yaml), so it is a runtime knob and not
# a constant the two sides must agree on. `config()` passes the live value to the C++ either
# way, so the two are never actually out of step -- only their defaults can be.
_ENV_DEFAULTS = {"range_max_m"}
_DEFAULTS_CHECKED = None                 # None: not looked at yet. str: the verdict.


def _hpp_defaults(path=None):
    """{struct: {field: value}} from gate_v2_core.hpp's scalar member initialisers.
    Array members (`double refine_arm_frac[2] = {...}`) do not match the pattern and are
    skipped; so is anything that is not a plain numeric or boolean literal."""
    out, cur = {}, None
    with io.open(path or _HPP, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _STRUCT_RE.match(line)
            if m:
                cur = out.setdefault(m.group(1), {})
                continue
            if cur is None:
                continue
            if line.startswith("};"):
                cur = None
                continue
            m = _HPP_RE.match(line)
            if not m:
                continue
            raw = m.group(2).strip()
            if raw in ("true", "false"):
                cur[m.group(1)] = (raw == "true")
            else:
                try:
                    cur[m.group(1)] = float(raw)
                except ValueError:
                    pass
    return out


def _check_defaults(hpp=None):
    """Compare every named threshold's DEFAULT between the Python dataclasses and
    gate_v2_core.hpp. Raises on a disagreement; returns the one-line verdict. Done once
    per process and remembered -- `hpp` (a {struct: {field: value}} dict) overrides both
    the file and the memo, which is how the test drives a divergence."""
    global _DEFAULTS_CHECKED
    if hpp is None and _DEFAULTS_CHECKED is not None:
        return _DEFAULTS_CHECKED
    if hpp is None and not os.path.exists(_HPP):
        _DEFAULTS_CHECKED = ("UNCHECKED: no %s beside this checkout, so only the FIELD NAMES "
                             "are verified against the .so" % os.path.basename(_HPP))
        print("[DET_V2_NATIVE] threshold defaults %s" % _DEFAULTS_CHECKED, flush=True)
        return _DEFAULTS_CHECKED
    if hpp is None:
        try:
            hpp = _hpp_defaults()
        except OSError as e:
            _DEFAULTS_CHECKED = "UNCHECKED: %r" % (e,)
            return _DEFAULTS_CHECKED
    pairs = (("SegmentConfig", _SEG_FIELDS, _cfg_class("gate_segment_v2", "SegmentConfig")),
             ("CornerConfig", _CORNER_FIELDS, _cfg_class("gate_corners_v2", "CornerConfig")),
             ("VerdictConfig", _VERDICT_FIELDS, _cfg_class("gate_verdict_v2", "VerdictConfig")),
             ("LocalizeConfig", _LOC_FIELDS,
              _cfg_class("gate_localize_filter_v2", "LocalizeConfig")))
    bad, n = [], 0
    for struct, names, cls in pairs:
        have = hpp.get(struct) or {}
        py = cls()
        for name in names:
            if name in _ENV_DEFAULTS or name not in have:
                continue
            pv = getattr(py, name)
            if isinstance(pv, (tuple, list, str)) or pv is None:
                continue
            n += 1
            cv = have[name]
            if isinstance(pv, bool) or isinstance(cv, bool):
                if bool(pv) != bool(cv):
                    bad.append("%s.%s: python %r, C++ %r" % (struct, name, pv, cv))
                continue
            if abs(float(pv) - float(cv)) > 1e-9 * max(1.0, abs(float(cv))):
                bad.append("%s.%s: python %g, C++ %g" % (struct, name, float(pv), float(cv)))
    if bad:
        raise NotImplementedError(
            "DET_V2_NATIVE=1: the Python configs and native/detector_v2/gate_v2_core.hpp "
            "disagree on %d threshold DEFAULT%s -- this is the mixed tree that flew on "
            "2026-09-19 (board_vs_checkout.md H0). Fix the tree, or set DET_V2_NATIVE=0.\n  "
            % (len(bad), "" if len(bad) == 1 else "s") + "\n  ".join(bad))
    out = "ok: %d thresholds agree with gate_v2_core.hpp" % n
    _DEFAULTS_CHECKED = out
    return out


def defaults_checked(hpp=None):
    """The verdict of `_check_defaults`, for a console banner or a run's meta.json."""
    try:
        return _check_defaults(hpp)
    except NotImplementedError as e:
        return "MISMATCH: %s" % e


def _fields(obj, names, what):
    """{name: value} for `names`, checking that the dataclass has exactly those fields."""
    have = tuple(f.name for f in dataclasses.fields(obj))
    missing = [n for n in names if n not in have]
    extra = [n for n in have if n not in names]
    if missing or extra:
        raise NotImplementedError(
            "DET_V2_NATIVE=1: %s's fields differ from native/detector_v2/gate_v2_core.hpp's "
            "(%s%s%s) -- port the change into the C++ or set DET_V2_NATIVE=0"
            % (what, "missing in Python: %s" % ", ".join(missing) if missing else "",
               "; " if missing and extra else "",
               "not in the C++: %s" % ", ".join(extra) if extra else ""))
    _check_defaults()
    return {n: getattr(obj, n) for n in names}


def mask_config(gd=None):
    """The strong mask's constants, read now from gate_detector's globals."""
    if gd is None:
        import gate_detector as gd
    if not getattr(gd, "_RED_MASK_FASTPATH", True):
        raise NotImplementedError("DET_V2_NATIVE=1: _RED_DOM_MARGIN/_RED_DOM_MIN_R < 1")
    return dict(
        red_dom_margin=int(gd._RED_DOM_MARGIN), red_dom_min_r=int(gd._RED_DOM_MIN_R),
        bright_ranges=[list(lo) + list(hi) for lo, hi in gd._BRIGHT_RED_RANGES],
        c2seg=bool(gd.DET_C2SEG), c2hyst=bool(gd.DET_C2HYST), c2bloom=bool(gd.DET_C2BLOOM),
        chroma_min=float(gd._RED_CHROMA_MIN), blown_min=int(gd._BLOWN_MIN),
        k5=np.ascontiguousarray(gd._K5, np.uint8))


# The config dataclasses, by module, looked up once. ONE native core carries all four sets
# of thresholds, so building a core for `detect_gates_v2` -- which in Python touches neither
# gate_verdict_v2 nor gate_localize_filter_v2 -- would otherwise import both at call time.
# gate_detector imports gate_verdict_v2 LAZILY and copes when it is absent
# (test_gate_detector_v2_path), so the switch must not turn that into a hard dependency.
# The CLASS is cached, never an instance: a test that moves a dataclass default still takes.
_CFG_CLASSES = {}


def _cfg_class(modname, clsname):
    cls = _CFG_CLASSES.get((modname, clsname))
    if cls is None:
        import importlib
        cls = _CFG_CLASSES[(modname, clsname)] = getattr(
            importlib.import_module(modname), clsname)
    return cls


def _defaults():
    """The four default config instances, without importing a module already looked up."""
    return (_cfg_class("gate_segment_v2", "SegmentConfig")(),
            _cfg_class("gate_corners_v2", "CornerConfig")(),
            _cfg_class("gate_verdict_v2", "VerdictConfig")(),
            _cfg_class("gate_localize_filter_v2", "LocalizeConfig")())


# The C++ path's speed knobs (native/detector_v2/SPEED.md rows 11-14 and "Results";
# gate_v2_core.hpp SpeedConfig). They are not fields of the frozen Python dataclasses, and each
# one changes the output when it fires. The defaults are the C++'s deployed ones
# (_gate_v2_native.speed_defaults(): the board runs this binding, so it must get the fast
# path), each overridable by its DET_V2_* variable; DET_V2_SPEED=0 turns every one off, and
# the native path is then the Python, candidate for candidate -- what
# tools/native/check_gate_v2.py (which sets it itself) relies on.
_SPEED_ENV = (
    ("prune_min_est_side_px", "DET_V2_PRUNE_MIN_EST_SIDE_PX", float),
    ("prune_max_range_m", "DET_V2_PRUNE_MAX_RANGE_M", float),
    ("max_candidates", "DET_V2_MAX_CANDIDATES", int),
    ("detect_budget_ms", "DET_V2_BUDGET_MS", float),
    ("rank_early_accept", "DET_V2_RANK_EARLY_ACCEPT", bool),
    ("demote_max_rounds", "DET_V2_DEMOTE_MAX_ROUNDS", int),
    ("demote_cheap_trials", "DET_V2_DEMOTE_CHEAP_TRIALS", bool),
    ("refine_samples", "DET_V2_REFINE_SAMPLES", int),
    # Far gates as BEARING-ONLY sightings (gate_v2_core.hpp SpeedConfig::far_bearing_only).
    # OFF in the C++ defaults, so DET_V2_FAR_BEARING=1 is the only way to get it, and
    # DET_V2_SPEED=0 (the exact-port parity check) empties the whole dict and so turns it off
    # as well -- it is a C++-only addition and has no Python reference to be checked against.
    ("far_bearing_only", "DET_V2_FAR_BEARING", bool),
    ("far_bearing_max", "DET_V2_FAR_BEARING_MAX", int),
    # The V3 x-ray arm (gate_v2_core.hpp XrConfig; docs/V3_XRAY.md). C++-only like the two above,
    # OFF by default and emptied with the rest by DET_V2_SPEED=0.
    ("xr_enable", "DET_V3_XR_ENABLE", bool),
    ("xr_max_per_frame", "DET_V3_XR_MAX", int),
    ("xr_gates", "DET_V3_XR_GATES", bool),
    ("xr_explained_min", "DET_V3_XR_EXPLAINED_MIN", float),
    ("xr_min_confirmed", "DET_V3_XR_MIN_CONFIRMED", int),
    ("xr_fill_min", "DET_V3_XR_FILL_MIN", float),
    ("xr_centre_tol_frac", "DET_V3_XR_CENTRE_TOL", float),
)


def far_bearing_only():
    """Whether the native path is emitting bearing-only results for far gates, i.e. whether
    a GateCorners may come back tagged `far_bearing_only` (gate_detector reads the same
    environment variable for the half of the flag that is pure Python -- clearing
    `range_trusted` on an EXTRACTED gate whose pose is past the localize window)."""
    return bool(speed_config().get("far_bearing_only", False))


def speed_off():
    """DET_V2_SPEED false: every speed knob off, the exact port."""
    return not params.get("DET_V2_SPEED", live=True)


def threads():
    """DET_V2_THREADS: the C++ pool's thread count, INCLUDING the calling thread (0 or 1 =
    the single-threaded path, -1 = the C++ default min(4, cores - 2); gate_v2_core.hpp
    SpeedConfig::threads). Not a speed knob -- the output is bit-identical at every count --
    so DET_V2_SPEED=0 leaves it alone."""
    v = params.get("DET_V2_THREADS", live=True)
    return -1 if v is None else int(v)


def speed_config():
    """The 'speed' dict: {} (everything off) under DET_V2_SPEED=0, else the C++ defaults with
    every DET_V2_* variable that is set overriding its knob."""
    if speed_off():
        return {}
    out = dict(_native_module().speed_defaults())
    for name, key, conv in _SPEED_ENV:
        v = params.get(key, live=True)
        if v is not None:
            out[name] = conv(v)
    return out


def _seg_cpp_only():
    """The C++-ONLY SegmentConfig knobs, as an override the caller may set from the
    environment. They are not fields of the frozen Python dataclass and so are not in
    `_SEG_FIELDS`: `defaults_checked()` pairs the Python's dataclass with that tuple only,
    exactly as it leaves `panel_print_kill` / `one_opening_merge` / `strong_restore` alone.

    `stacked_pair_split` (gate_v2_core.hpp: one component twice as tall as it is wide is two
    gates stacked, and each half is entered at its own extent) is ON in the C++ default, so
    flight never sends this key at all. DET_V2_STACK_SPLIT=0 is how the rule is PRICED --
    run the pipeline without it, the method of FINAL_STATE_2026-09-20's method notes, never a
    census of a reason string.
    """
    v = params.get("DET_V2_STACK_SPLIT", live=True)
    out = {} if v is None else {"stacked_pair_split": bool(v)}
    # DET_V3_SEG_CHROMA (gate_v2_core.hpp SegmentConfig::chroma_*; docs/V3_XRAY.md 5f): sent only
    # when on, so off is the dict as it was
    if params.get("DET_V3_SEG_CHROMA", live=True):
        out["chroma_shade"] = True
        for key, field in (("DET_V3_SEG_CHROMA_R_MIN", "chroma_r_min"), ("DET_V3_SEG_CHROMA_HUE_DEG", "chroma_hue_deg"),
                           ("DET_V3_SEG_CHROMA_NOISE_K", "chroma_noise_k"),
                           ("DET_V3_SEG_CHROMA_GAIN_MIN", "chroma_gain_min"),
                           ("DET_V3_SEG_CHROMA_GROW_MIN", "chroma_grow_min"),
                           ("DET_V3_SEG_CHROMA_CHANGED_ONLY", "chroma_changed_only"),
                           ("DET_V3_SEG_CHROMA_MAX_CANDIDATES", "chroma_max_candidates")):
            x = params.get(key, live=True)
            if x is not None:
                out[field] = float(x)
    return out


def _with_union(seg_cfg, seg_dict):
    seg_dict.update(_union_segment(seg_cfg, seg_dict))
    seg_dict.update(cref_segment())
    return seg_dict


def _gravity_corners(cfg):
    """DET_V3_GRAVITY_POSE's corners-dict keys (gate_v2_core.hpp CornerConfig::gravity_*); {} with it off, so the
    dict is what it was. On by the live parameter or by the config object's own field."""
    out = {}
    if bool(params.get("DET_V3_GRAVITY_POSE", live=True)):
        out.update(gravity_pose=True, gravity_reproj_px=float(params.get("DET_V3_GRAVITY_REPROJ_PX", live=True)))
    # DET_V3_OCCLUSION_FIT (CornerConfig::occlusion_fit, NetStage::frame): the net's corners hidden behind a nearer gate's ring are held
    # out, and such an instance is fitted with the upright prior; sent only when on. Needs gravity_reproj_px (its residual bar).
    if bool(params.get("DET_V3_OCCLUSION_FIT", live=True)):
        out.update(occlusion_fit=True, gravity_reproj_px=float(params.get("DET_V3_GRAVITY_REPROJ_PX", live=True)))
    if bool(params.get("DET_V3_GRAVITY_DROP_ONE", live=True)):
        out.update(gravity_reproj_px=float(params.get("DET_V3_GRAVITY_REPROJ_PX", live=True)), gravity_drop_one=True,
                   gravity_drop_factor=float(params.get("DET_V3_GRAVITY_DROP_FACTOR", live=True)))
    return out


def cref_segment():
    """DET_V3_CREF's segment-dict keys (gate_v2_core.hpp SegmentConfig::cref_*); {} with it off, so the
    dict is what it was."""
    cc = bool(params.get("DET_V3_CREF_CHROMA_CANDS", live=True))
    fb = bool(params.get("DET_V3_CREF_FALLBACK", live=True))
    if not (cc or fb):
        return {}
    return {"cref_chroma_cands": int(cc), "cref_fallback": int(fb),
            "cref_tilt_deg": float(params.get("DET_V3_CREF_TILT_DEG", live=True))}


def union_arms():
    """DET_V3_UNION_ARMS parsed: a list of arms, each a tuple of (params key, segment field, value).
    Only segment-stage tunables (v3_tune.TUNABLES, stage 'segment', a dataclass field) can make an arm:
    anything else raises here, which on the board is at the core's construction (PREFLIGHT)."""
    import v3_tune
    s = str(params.get("DET_V3_UNION_ARMS", live=True) or "").strip()
    if not s:
        return []
    known = {k: (st, f, conv, cpp) for k, st, f, conv, _d, cpp in v3_tune.TUNABLES}
    arms = []
    for arm in s.split(","):
        moves = []
        for mv in arm.split("&"):
            k, sep, v = mv.strip().partition("=")
            if not sep or k not in known:
                raise params.ParamError("DET_V3_UNION_ARMS %r: %r is not KEY=VALUE of a v3_tune key" % (s, mv))
            st, f, conv, cpp = known[k]
            if st != "segment" or cpp:
                raise params.ParamError("DET_V3_UNION_ARMS %r: %s is a %s key; only segment fields make an arm"
                                        % (s, k, st))
            moves.append((k, f, conv(v)))
        arms.append(tuple(moves))
    return arms


def _union_segment(seg_cfg, seg_dict):
    """The union arms as segment-dict keys (union_n, union_<i>, union_max_candidates); {} when off,
    so with the arm off the dict is what it was."""
    arms = union_arms()
    if not arms:
        return {}
    import dataclasses
    out = {"union_n": len(arms), "union_max_candidates": int(params.get("DET_V3_UNION_MAX_CANDIDATES", live=True)),
           "union_gate_w_px": float(params.get("DET_V3_UNION_GATE_W_PX", live=True)),
           "union_gate_nocand_every": int(params.get("DET_V3_UNION_GATE_NOCAND_EVERY", live=True))}
    base_cpp = {k: v for k, v in seg_dict.items() if k not in _SEG_FIELDS and not k.startswith("chroma")}
    for i, moves in enumerate(arms):
        arm_cfg = dataclasses.replace(seg_cfg, **{f: v for _k, f, v in moves})
        out["union_%d" % i] = dict(_fields(arm_cfg, _SEG_FIELDS, "gate_segment_v2.SegmentConfig"), **base_cpp)
    return out


def config(K, dist, img_w, img_h, seg_cfg=None, cfg=None, vcfg=None, lcfg=None):
    """The native configuration: K/dist from the caller (camera_model on the Python side,
    never re-read from JSON in the C++) and every threshold from the Python config objects."""
    dseg, dcfg, dvcfg, dlcfg = _defaults()
    seg_cfg = seg_cfg if seg_cfg is not None else dseg
    cfg = cfg if cfg is not None else dcfg
    vcfg = vcfg if vcfg is not None else dvcfg
    lcfg = lcfg if lcfg is not None else dlcfg
    # V3 sweep tunables (flight_client/v3_tune.py): every DET_V3_T_* null -> the same objects and
    # no extra keys, so the dict is what it was before they existed.
    import v3_tune
    seg_cfg, cfg = v3_tune.apply("segment", seg_cfg), v3_tune.apply("corners", cfg)
    vcfg, lcfg = v3_tune.apply("verdict", vcfg), v3_tune.apply("localize", lcfg)
    d = None if dist is None else np.asarray(dist, np.float64).ravel()
    return dict(
        K=np.ascontiguousarray(np.asarray(K, np.float64).reshape(3, 3)),
        dist=None if d is None else np.ascontiguousarray(d),
        img_w=int(img_w), img_h=int(img_h),
        mask=dict(mask_config(), **v3_tune.cpp_extra("mask")),
        segment=_with_union(seg_cfg, dict(_fields(seg_cfg, _SEG_FIELDS, "gate_segment_v2.SegmentConfig"),
                                          **_seg_cpp_only())),
        corners=dict(_fields(cfg, _CORNER_FIELDS, "gate_corners_v2.CornerConfig"),
                     **v3_tune.cpp_extra("corners"), **_gravity_corners(cfg)),
        verdict=dict(_fields(vcfg, _VERDICT_FIELDS, "gate_verdict_v2.VerdictConfig"),
                     **v3_tune.cpp_extra("verdict"),
                     # DET_V3_EXT_BG_RAY_FRAC (gate_v2_core.hpp VerdictConfig::ext_bg_ray_frac): sent only when > 0
                     **({"ext_bg_ray_frac": float(params.get("DET_V3_EXT_BG_RAY_FRAC", live=True))}
                        if float(params.get("DET_V3_EXT_BG_RAY_FRAC", live=True) or 0.0) > 0.0 else {}),
                     # DET_V3_EXT_BG_BEHIND (VerdictConfig::ext_bg_behind): sent only when on
                     **({"ext_bg_behind": True} if params.get("DET_V3_EXT_BG_BEHIND", live=True) else {}),
                     **({"ext_bg_behind_through": True} if params.get("DET_V3_EXT_BG_BEHIND_THROUGH", live=True) else {})),
        localize=dict(_fields(lcfg, _LOC_FIELDS, "gate_localize_filter_v2.LocalizeConfig"),
                      # DET_V3_FILTER_COLOUR_GUARD_FIX (docs/V3_XRAY.md 5d): sent only when on
                      **({"colour_guard_fix": True}
                         if params.get("DET_V3_FILTER_COLOUR_GUARD_FIX", live=True) else {})),
        speed=speed_config(), threads=threads())


_GPU_SET = False


def _native_module():
    global _GPU_SET
    try:
        import _gate_v2_native
    except ImportError as e:
        raise ImportError("DET_V2_NATIVE=1 but the native v2 detector is not built for this "
                          "Python: run native/build.sh detector_v2 (%s)" % e) from e
    if not _GPU_SET and hasattr(_gate_v2_native, "set_gpu"):
        # DET_V2_GPU=0 forbids the CUDA dense stage (native/detector_v2/cuda) even when the
        # module was built with the CUDA stage (build.sh --cuda 1) and a device answers; the output is the same
        # either way (the kernels are integer-exact and self-tested), this is a speed knob.
        # Process-wide, applied once, at the first use of the module.
        _gate_v2_native.set_gpu(bool(params.get("DET_V2_GPU", live=True)))
        _GPU_SET = True
    return _gate_v2_native


def gpu_status():
    """What the GPU dense stage has: 'cuda: <device> (sm_NN), runtime X driver Y' when it is
    built and a device answers, else 'cuda: not built' or why it retired itself."""
    m = _native_module()
    return m.gpu_status() if hasattr(m, "gpu_status") else "cuda: not built"


def core(K=None, dist=None, img_w=None, img_h=None, seg_cfg=None, cfg=None, vcfg=None, lcfg=None):
    """A native v2 core configured from the Python objects now."""
    import camera_model as cm
    if K is None:
        K = cm.CAMERA_MATRIX
    if dist is None:
        dist = cm.DIST_COEFFS
    if img_w is None:
        img_w = int(getattr(cm, "IMG_W", 0))
    if img_h is None:
        img_h = int(getattr(cm, "IMG_H", 0))
    return _native_module().NativeV2(config(K, dist, img_w, img_h, seg_cfg, cfg, vcfg, lcfg))


# --------------------------------------------------------------------------
# the core cache: one per distinct (K, dist, size, configs)
# --------------------------------------------------------------------------
_CORES = {}


def _key(K, dist, img_w, img_h, seg_cfg, cfg, vcfg, lcfg):
    def cfg_key(o, names):
        return None if o is None else tuple(_hashable(getattr(o, n)) for n in names)
    return (_hashable(K), _hashable(dist), img_w, img_h, cfg_key(seg_cfg, _SEG_FIELDS),
            cfg_key(cfg, _CORNER_FIELDS), cfg_key(vcfg, _VERDICT_FIELDS),
            cfg_key(lcfg, _LOC_FIELDS), tuple(sorted(speed_config().items())), threads(),
            __import__("v3_tune").active(), bool(params.get("DET_V3_FILTER_COLOUR_GUARD_FIX", live=True)),
            tuple(sorted(_seg_cpp_only().items())),
            tuple(sorted(_seg_cpp_only().items())), tuple(union_arms()),
            params.get("DET_V3_UNION_MAX_CANDIDATES", live=True), params.get("DET_V3_UNION_GATE_W_PX", live=True),
            params.get("DET_V3_UNION_GATE_NOCAND_EVERY", live=True), tuple(sorted(cref_segment().items())),
            # the verdict's C++-only knobs config() sends (a core built under one value never answers for another)
            params.get("DET_V3_EXT_BG_RAY_FRAC", live=True), bool(params.get("DET_V3_EXT_BG_BEHIND", live=True)),
            bool(params.get("DET_V3_EXT_BG_BEHIND_THROUGH", live=True)), bool(params.get("DET_V3_OCCLUSION_FIT", live=True)))


def _hashable(v):
    if v is None:
        return None
    if isinstance(v, np.ndarray):
        return v.tobytes()
    if isinstance(v, (list, tuple)):
        return tuple(_hashable(x) for x in v)
    return v


def _core_for(img_bgr, K=None, dist=None, seg_cfg=None, cfg=None, vcfg=None, lcfg=None):
    """The core for these settings, built once. Every argument is resolved to the value the
    Python default would use BEFORE the cache key is made, so a caller that passes the
    defaults explicitly and one that passes None share a core (and its profile counters)."""
    import camera_model as cm
    if K is None:
        K = cm.CAMERA_MATRIX
    if dist is None:
        dist = cm.DIST_COEFFS
    dseg, dcfg, dvcfg, dlcfg = _defaults()
    if seg_cfg is None:
        seg_cfg = dseg
    if cfg is None:
        cfg = dcfg
    if vcfg is None:
        vcfg = dvcfg
    if lcfg is None:
        lcfg = dlcfg
    h, w = img_bgr.shape[:2]
    k = _key(K, dist, w, h, seg_cfg, cfg, vcfg, lcfg)
    c = _CORES.get(k)
    if c is None:
        c = _CORES[k] = core(K, dist, w, h, seg_cfg, cfg, vcfg, lcfg)
    return c


def _img(img_bgr):
    a = np.asarray(img_bgr)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError("DET_V2_NATIVE: expected an HxWx3 uint8 BGR image")
    return np.ascontiguousarray(a)


# --------------------------------------------------------------------------
# tuples -> the Python dataclasses (the real ones, from the modules themselves)
# --------------------------------------------------------------------------
def _cand(t):
    import gate_segment_v2 as gs2
    (cid, outer_pts, outer_all_pts, hole_pts, bbox, area_px, hole_area_px, touches, clipped,
     opening_ok, est_outer_side_px, split_from, merged_junk, mask, trace, nested_in,
     stacked_half) = t
    return gs2.GateCandidate(
        cid=cid, outer_pts=outer_pts, outer_all_pts=outer_all_pts, hole_pts=hole_pts,
        bbox=bbox, area_px=area_px, hole_area_px=hole_area_px, touches=touches,
        clipped=clipped, opening_ok=opening_ok, est_outer_side_px=est_outer_side_px,
        split_from=split_from, merged_junk=merged_junk, mask=mask, trace=trace,
        nested_in=nested_in, stacked_half=stacked_half)


def _pose(t):
    import gate_corners_v2 as gc2
    if t is None:
        return None
    (rvec, tvec, R, normal_cam, range_m, reproj_max_px, rms_px, n_pts, used_mask, residuals_px,
     facing, gravity) = t
    return gc2.SubsetSolution(
        rvec=rvec, tvec=tvec, R=R, normal_cam=normal_cam, range_m=range_m,
        reproj_max_px=reproj_max_px, rms_px=rms_px, n_pts=n_pts, used_mask=used_mask,
        residuals_px=residuals_px, facing=facing, gravity=bool(gravity))


def _gc(t):
    import gate_corners_v2 as gc2
    uv8, vis8, src8, pose, pose_trusted, demoted, reasons, cand, centre_uv = t
    # py: vis8 = np.zeros(8, dtype=int) -- np.int_, which is not int64 on every platform,
    # so the dtype is taken from numpy here rather than fixed in the C++.
    vis8 = np.asarray(vis8, dtype=int)
    g = gc2.GateCorners(uv8=uv8, vis8=vis8, src8=src8, pose=_pose(pose),
                        pose_trusted=pose_trusted, demoted=demoted, reasons=reasons,
                        cand=_cand(cand))
    # `centre_uv` is NOT a field of the frozen dataclass (which may not be edited) and is set
    # here as a plain attribute: (u, v) distorted pixels for a `far_bearing_only` emit --
    # the candidate's hole or mask centroid, the gate centre of a candidate whose corners
    # were deliberately never extracted -- and None on every ordinary detection, whose centre
    # is its corners. GateCorners is a plain @dataclass (no __slots__), so this takes.
    # Consumers use `getattr(gc, "centre_uv", None)`: a GateCorners the frozen Python built
    # has no such attribute at all.
    g.centre_uv = None if centre_uv is None else (float(centre_uv[0]), float(centre_uv[1]))
    return g


def _verdict(t):
    import gate_verdict_v2 as gv2
    label, score, reasons = t
    return gv2.Verdict(label=label, score=score, reasons=reasons)


# --------------------------------------------------------------------------
# the replacements
# --------------------------------------------------------------------------
# The strong mask of the LAST frame detect_gates_v2 segmented, keyed on the frame OBJECT
# (identity, as gate_detector._v2_frame is), for the classical detector that runs next on the
# same frame: one `_red_gate_mask` per frame instead of two (SPEED.md row 15).
_LAST_STRONG = [None, None]


def last_strong_mask(img_bgr):
    """The strong mask the native core used for `img_bgr`, if it is the frame object the last
    detect_gates_v2 call segmented; else None. HxW uint8 0/255, the classical
    `_red_gate_mask(img_bgr)` byte for byte (the same C++ computes both)."""
    return _LAST_STRONG[1] if _LAST_STRONG[0] is img_bgr else None


def detect_gates_v2(img_bgr, K=None, dist=None, seg_cfg=None, cfg=None, debug=None,
                    strong_mask=None, upright=None):
    """gate_corners_v2.detect_gates_v2, native (same arguments, same objects back).

    `strong_mask` (native only): the classical detector's `_red_gate_mask(img_bgr)` of THIS
    frame (HxW uint8, 0/255) when the caller has just computed it; the segmenter's strong mask
    is that same function, so it is taken as is instead of computed again (SPEED.md row 15,
    2.2 ms on the laptop, ~5 ms on the Orin). The output is identical either way. The mask the
    frame was segmented with is kept for `last_strong_mask(img_bgr)`.
    """
    if debug is not None:
        if upright is None:
            return _PY["detect_gates_v2"](img_bgr, K, dist, seg_cfg, cfg, debug)
        return _PY["detect_gates_v2"](img_bgr, K, dist, seg_cfg, cfg, debug, upright=upright)
    if (_PIPE_CACHE[0] is img_bgr and _PIPE_CACHE[1] is not None
            and seg_cfg is None and cfg is None):
        # this frame came out of the pipeline, on these configs -- and with the Upright it was
        # submitted with (vision_proc passes the same one to the submit and to the detector)
        return _PIPE_CACHE[1]
    c = _core_for(img_bgr, K=K, dist=dist, seg_cfg=seg_cfg, cfg=cfg)
    strong = None
    if strong_mask is not None:
        strong = np.ascontiguousarray(np.asarray(strong_mask))
        if strong.dtype != np.uint8 or strong.shape != img_bgr.shape[:2]:
            raise ValueError("DET_V2_NATIVE: strong_mask must be an HxW uint8 mask of the frame")
    tuples, used = (c.detect_gates_v2(_img(img_bgr), strong, True) if upright is None
                    else c.detect_gates_v2(_img(img_bgr), strong, True, upright.as_tuple()))
    _LAST_STRONG[0], _LAST_STRONG[1] = img_bgr, used
    return [_gc(t) for t in tuples]


def judge_all(gcs, img_bgr=None, K=None, cfg=None):
    """gate_verdict_v2.judge_all, native."""
    gcs = list(gcs or [])
    if not gcs:
        return []
    if cfg is None:                             # a custom VerdictConfig is not what ran
        cached = _pipe_verdicts(gcs, img_bgr)   # this frame came out of the pipeline
        if cached is not None:
            return cached
    if img_bgr is None:
        return _PY["judge_all"](gcs, img_bgr, K, cfg)      # no image: the C++ needs one for `dom`
    c = _core_for(img_bgr, K=K, vcfg=cfg)
    return [_verdict(t) for t in c.judge_all(gcs, _img(img_bgr))]


# --------------------------------------------------------------------------
# frame pipelining (DET_V2_PIPELINE=1)
# --------------------------------------------------------------------------
# The segmentation of frame k+1 overlaps the corners + verdict of frame k on two C++ threads
# (native/detector_v2/pipeline_async_v2.cpp). The caller submits every frame and polls the
# one before it: the output per frame is what detect_gates_v2 + judge_all give synchronously,
# it simply arrives one frame later. The poll INSTALLS the frame's result here, so the
# ordinary Python path -- gate_hold.measure -> detect_and_observe_v2 -> _v2_detect / _v2_judge
# -- runs unchanged on it and recomputes nothing: the frame object the poll hands back is the
# one to measure (the cache is keyed on its identity, as gate_detector._v2_frame is).
_PIPE_CACHE = [None, None, None, None]   # img, gcs, verdicts, strong mask -- one frame
_PIPE_CORE = [None]                      # the core the frames were submitted to
_PIPE_MS = [0.0, 0.0]                    # the last polled frame's seg_ms, cor_ms (C++ wall)


def pipeline_enabled():
    """DET_V2_PIPELINE=1: the caller drives submit/poll instead of calling detect directly.
    ON by default since 2026-09-21 pm (every run profile set it from 2026-09-20; Frodo 0192
    flew it; off until then) -- it costs one frame of latency (the ESKF rewinds to each
    frame's own capture time, so the fix is late-arriving, not misdated). DET_V2_PIPELINE=0
    turns it off."""
    return bool(params.get("DET_V2_PIPELINE", live=True))


def pipeline_submit(img_bgr, t_cap, K=None, dist=None, upright=None):
    """Queue a frame; returns its seq (0, 1, 2, ... in submission order). Blocks while more
    than a few frames are in flight. The frame is copied in the C++, but not until this
    returns: do not overwrite the array before it does."""
    c = _PIPE_CORE[0]
    if c is None:
        c = _PIPE_CORE[0] = _core_for(img_bgr, K=K, dist=dist)
    if upright is None:
        return int(c.pipeline_submit(_img(img_bgr), float(t_cap)))
    # --gate-upright level: the frame's Upright travels with it to the corner stage's thread
    return int(c.pipeline_submit(_img(img_bgr), float(t_cap), None, upright.as_tuple()))


def pipeline_poll(wait=True):
    """The next finished frame IN SUBMISSION ORDER as (t_cap, img, gcs, verdicts), or None.

    `img` is the pipeline's own copy of the frame -- the object the corners belong to, and
    the one to hand to the rest of the detector: `detect_gates_v2(img)`, `judge_all(gcs, img)`
    and `last_strong_mask(img)` all answer for it out of the cache this fills."""
    c = _PIPE_CORE[0]
    if c is None:
        return None
    r = c.pipeline_poll(bool(wait))
    if r is None:
        return None
    _seq, t_cap, img, gts, vts, strong, seg_ms, cor_ms = r
    gcs = [_gc(t) for t in gts]
    verdicts = [_verdict(t) for t in vts]
    _PIPE_CACHE[0], _PIPE_CACHE[1], _PIPE_CACHE[2], _PIPE_CACHE[3] = img, gcs, verdicts, strong
    _LAST_STRONG[0], _LAST_STRONG[1] = img, strong   # the classical detector's turn on it
    _PIPE_MS[0], _PIPE_MS[1] = float(seg_ms), float(cor_ms)
    return (float(t_cap), img, gcs, verdicts)


def _pipe_verdicts(gcs, img_bgr):
    """The cached verdicts when `gcs` are (object for object) the pipeline's last frame's."""
    img, cgcs, cvs = _PIPE_CACHE[0], _PIPE_CACHE[1], _PIPE_CACHE[2]
    if img is None or img_bgr is not img or cgcs is None or len(gcs) != len(cgcs):
        return None
    for a, b in zip(gcs, cgcs):
        if a is not b:
            return None
    return cvs


def pipeline_pending():
    c = _PIPE_CORE[0]
    return int(c.pipeline_pending()) if c is not None else 0


def pipeline_last_ms():
    """(seg_ms, cor_ms) of the last polled frame: the two stages' wall times in the C++."""
    return (_PIPE_MS[0], _PIPE_MS[1])


def pipeline_throughput_hz():
    c = _PIPE_CORE[0]
    return float(c.pipeline_throughput_hz()) if c is not None else 0.0


def pipeline_stop():
    """Stop the stage threads (idempotent). Poll the last frame BEFORE this: nothing still in
    flight is finished. The synchronous path is usable again afterwards."""
    c = _PIPE_CORE[0]
    if c is not None:
        c.pipeline_stop()
    _PIPE_CACHE[0] = _PIPE_CACHE[1] = _PIPE_CACHE[2] = _PIPE_CACHE[3] = None


def _make_filter_class(base):
    class NativeLocalizeFilter(base):
        """gate_localize_filter_v2.LocalizeFilter with update() in C++ (see gate_v2_native).

        The tracks live in the C++ object, so `self.tracks` is not the state any more; the
        rest of the Python class is inherited unchanged.
        """
        native = True

        def __init__(self, cfg=None):
            super().__init__(cfg)
            self._core = None
            self._K = None

        def update(self, k, gcs, verdicts, fx, img_bgr=None, K=None, upright=None):
            gcs = list(gcs)
            if img_bgr is None:                 # the colour tests need the frame; fall back
                return super().update(k, gcs, verdicts, fx, img_bgr=img_bgr, K=K, upright=upright)
            if self._core is None:
                # its OWN core, never one from the cache: the tracks (the 3-of-10 window)
                # live in the C++ object, and two filters must not share them.
                h, w = img_bgr.shape[:2]
                self._core = core(K=K, img_w=w, img_h=h, lcfg=self.cfg)
                import gate_localize_filter_v2 as _glf   # anygap DET_V2_SIZE_ANGULAR, read per filter like the Python
                if getattr(_glf, "DET_V2_SIZE_ANGULAR", False):
                    self._core.filter_set_size_angular(True)
                self._K = K
            elif K is not self._K and not (K is None and self._K is None):
                # rebuilding would silently empty the track window, which is state this
                # filter is entirely about; a caller changing K mid-run is a bug, not a knob.
                raise ValueError("DET_V2_NATIVE: LocalizeFilter.update got a different K than "
                                 "the one it was built with; make a new filter instead")
            labels = [getattr(v, "label", v) for v in verdicts]
            if upright is None:
                return [tuple(x) for x in
                        self._core.filter_update(int(k), gcs, labels, float(fx), _img(img_bgr))]
            return [tuple(x) for x in
                    self._core.filter_update(int(k), gcs, labels, float(fx), _img(img_bgr), upright.as_tuple())]

    NativeLocalizeFilter.__qualname__ = NativeLocalizeFilter.__name__ = "LocalizeFilter"
    return NativeLocalizeFilter


_FILTER_CLASSES = {}


def native_filter_class(glf=None):
    if glf is None:
        import gate_localize_filter_v2 as glf
    base = getattr(glf, "_PyLocalizeFilter", glf.LocalizeFilter)
    if base not in _FILTER_CLASSES:
        _FILTER_CLASSES[base] = _make_filter_class(base)
    return _FILTER_CLASSES[base]


_INSTALLED = False


def install():
    """DET_V2_NATIVE=1: `gate_corners_v2.detect_gates_v2`, `gate_verdict_v2.judge_all` and
    `gate_localize_filter_v2.LocalizeFilter` become the native ones -- exactly those three,
    which is everything a caller of the v2 path goes through. Idempotent."""
    global _INSTALLED
    if _INSTALLED:
        return
    _native_module()                            # fail at import, not at the first frame
    import gate_corners_v2 as gc2
    import gate_localize_filter_v2 as glf
    import gate_verdict_v2 as gv2
    _defaults()                                 # look the four config classes up now, while
    _PY["detect_gates_v2"] = gc2.detect_gates_v2   # every module is importable
    _PY["judge_all"] = gv2.judge_all
    glf._PyLocalizeFilter = glf.LocalizeFilter
    gc2.detect_gates_v2 = detect_gates_v2
    gv2.judge_all = judge_all
    glf.LocalizeFilter = native_filter_class(glf)
    _INSTALLED = True


def uninstall():
    """Put the Python functions back (the parity check runs both sides in one process)."""
    global _INSTALLED
    if not _INSTALLED:
        return
    import gate_corners_v2 as gc2
    import gate_localize_filter_v2 as glf
    import gate_verdict_v2 as gv2
    gc2.detect_gates_v2 = _PY["detect_gates_v2"]
    gv2.judge_all = _PY["judge_all"]
    glf.LocalizeFilter = glf._PyLocalizeFilter
    _INSTALLED = False


if DET_V2_NATIVE:
    # Importing this module with the switch on installs the native path, so a caller that
    # cannot edit the three modules only has to `import gate_v2_native`. The one-line hook at
    # the end of gate_corners_v2.py (see native/README.md) does exactly this.
    install()
