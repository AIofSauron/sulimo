#!/usr/bin/env python3
"""The configuration bundle of the ROS 2 nodes: every layer resolved once, in Python, and handed
to the C++ as typed values (docs/architecture/cpp-port-and-ros2.md, "Configuration").

    python3 -s tools/ros2/bundle.py --out bundle.yaml -- <start_sequence options>

The options are start_sequence.py's own (`--drone gollum --profile course ...`), resolved by its
own parser (seqlib.args.parse_args: autonomy.yaml, the profile, the attempt file, the command
line, params.yaml). What comes out is one file with a section per node -- the same typed
configurations the in-process C++ modules are handed (seqlib.core_cfg's sequencer, guidance and
fusion, native_ctl.flight_law_cfg, the filter's own settings), the course's race path as tables,
the map, and every parameter with its source -- so
no node reads a YAML layer, a parameter file or an environment variable. The file is JSON, which
is YAML: the nodes read it with yaml-cpp. A float is written with repr (it round-trips exactly);
inf and nan as YAML's .inf / .nan.

The launch files call `make(argv, plan)` and pass the file's path to every node (parameter `bundle`).

ONE RUN FILE (2026-11-20, seqlib/run_file.py): `--run runs/planned/ml_gsc.yaml` makes the bundle of a planned run, and `--print` shows
what it resolves to -- every launch argument, every node parameter, the transport, each with its source, and the overrides typed on
the command line (`--set launch_arg=value`, `--override node.parameter=value`) -- without launching anything. The bundle holds the
resolution: `run` (the run file's and its layers' sha256 and CONTENT), `launch_args`, `node_params`, `ros`, `overrides`, `flight`.
A drone run (`--launch drone`, the default) resolves as the drone launch does: a DRY RUN (seq.dry_run true) unless `--set fly=true`.
An argument no launch has (`--set nonsense_arg=7`, `--set dry_run=true`) is refused.

    python3 -s tools/ros2/bundle.py --run runs/planned/ml_gsc.yaml --print
    python3 -s tools/ros2/bundle.py --run runs/planned/ml_gsc.yaml --out bundle.json
"""
import argparse
import json
import math
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in ("onboard/msp", "onboard", "flight_client"):
    _q = os.path.join(REPO, _p)
    if _q not in sys.path:
        sys.path.insert(0, _q)


def _plain(x):
    """numpy and tuples down to lists, floats, ints, bools and strings; inf/nan as YAML's."""
    import numpy as np
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_plain(v) for v in (x.tolist() if isinstance(x, np.ndarray) else x)]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isnan(x):
            return ".nan"
        if math.isinf(x):
            return ".inf" if x > 0 else "-.inf"
        return x
    if x is None or isinstance(x, str):
        return x
    return str(x)


def _dump_settings(text, pid_profile):
    """A Betaflight `dump all`'s settings: (the global ones, PID profile `pid_profile`'s, the active
    rate profile's). The dump ends by selecting the active profiles again, so the last
    `rateprofile N` line names the active rate profile."""
    glob, prof, rate = {}, {}, {}
    block, active_rate = ("global", 0), 0
    for line in text.splitlines():
        words = line.split()
        if len(words) == 2 and words[0] in ("profile", "rateprofile") and words[1].isdigit():
            block = (words[0], int(words[1]))
            if words[0] == "rateprofile":
                active_rate = int(words[1])
            continue
        if len(words) >= 4 and words[0] == "set" and words[2] == "=":
            d = glob if block[0] == "global" else (prof if block[0] == "profile" else rate).setdefault(block[1], {})
            d[words[1]] = " ".join(words[3:])
    return glob, prof.get(pid_profile, {}), rate.get(active_rate, {})


def _dump_features(text):
    """The dump's `feature` lines as {name: on}: `feature -X` off, `feature X` on, the last word on X wins (a dump
    lists every feature off, then the ones on)."""
    out = {}
    for line in text.splitlines():
        words = line.split()
        if len(words) == 2 and words[0] == "feature":
            name = words[1].lstrip("-")
            out[name] = not words[1].startswith("-")
    return out


def fc_terms(pf, which, g, p, r, feats, num, prof):
    """The fc dict's Betaflight 4.4.3 terms for set `which` (the plant file's `fc_terms`: a list of FC_TERMS names per
    set, none for a set it does not name): each switched on carries the dump's numbers, each off its off value, so
    the bundle says which emulation flew. Raises on an unknown term."""
    on = list((pf.get("fc_terms") or {}).get(which) or [])
    bad = [t for t in on if t not in FC_TERMS]
    if bad:
        raise SystemExit(f"bundle: the plant file's fc_terms.{which} names {bad}; the terms are {FC_TERMS}")
    out = dict(throttle_curve=False, thr_mid=50.0, thr_expo=0.0, thrust_linear=0.0, tpa_rate=0.0, tpa_breakpoint=1350.0,
               tpa_pd=False, airmode=False, airmode_start_pct=25.0, dyn_idle_min_rpm=0.0)
    rate = "the active rate profile"
    if "throttle_curve" in on:
        out.update(throttle_curve=True, thr_mid=num(r, "thr_mid", rate), thr_expo=num(r, "thr_expo", rate))
    if "thrust_linear" in on:
        out.update(thrust_linear=num(p, "thrust_linear", prof))
    if "tpa" in on:
        mode = p.get("tpa_mode", "")
        if mode not in ("D", "PD"):
            raise SystemExit(f"bundle: {prof}'s tpa_mode is {mode!r}, not D or PD")
        out.update(tpa_rate=num(p, "tpa_rate", prof), tpa_breakpoint=num(p, "tpa_breakpoint", prof), tpa_pd=mode == "PD")
    if "airmode" in on:
        if "AIRMODE" not in feats:
            raise SystemExit("bundle: the dump has no `feature AIRMODE` line")
        out.update(airmode=bool(feats["AIRMODE"]), airmode_start_pct=num(g, "airmode_start_throttle_percent", "the global settings"))
    if "dyn_idle" in on:
        if g.get("dshot_bidir", "OFF") == "ON":           # mixer_init.c: dynamic idle needs the ESCs' telemetry
            out.update(dyn_idle_min_rpm=num(p, "dyn_idle_min_rpm", prof) * 100.0,
                       dyn_idle_p=num(p, "dyn_idle_p_gain", prof), dyn_idle_i=num(p, "dyn_idle_i_gain", prof),
                       dyn_idle_d=num(p, "dyn_idle_d_gain", prof),
                       dyn_idle_max_increase=num(p, "dyn_idle_max_increase", prof))
    return out


def _drag_end(pf, end, kq_v5):
    """drag_kl / drag_kq of the plant file's `drag` end (`high`: kq the V5 model's, kl 0, the legacy set's drag;
    `low`: the measured linear, kq 0). A file without `drag` flies `high`."""
    d = pf.get("drag")
    if not d or end == "high":
        return dict(drag_kl=float(d["high"].get("kl", 0.0)) if d else 0.0, drag_kq=kq_v5)
    if end not in d:
        raise SystemExit(f"bundle: --sim-drag {end}: the plant file's drag ends are {sorted(k for k in d if k != 'note')}")
    return dict(drag_kl=float(d[end]["kl"]), drag_kq=float(d[end]["kq"]))


# the numbers the plant owns (quad_plant.hpp Airframe, less what the stack says: hover_throttle, v_ref, v_exp, cells)
PLANT_OWN = ("mass_kg", "arm_m", "ixx", "iyy", "izz", "yaw_torque_m", "rot_damping", "twr", "radius_m", "thrust_exp",
             "motor_tau_s", "drag_kl", "drag_kq", "drag_dz", "capacity_ah", "cell_v_rest", "cell_v_empty", "r_int",
             "i_hover", "i_idle", "rpm_hover")
PLANT_SETS = ("nominal", "legacy")
# Betaflight 4.4.3's terms the plant can emulate (quad_plant.hpp Betaflight), each switched on per set by the plant
# file's `fc_terms`, its numbers from the dump
FC_TERMS = ("throttle_curve", "thrust_linear", "tpa", "airmode", "dyn_idle")


def plant_set(pf, which, a, params, dump_capacity_ah):
    """The plant's own numbers (PLANT_OWN) for --sim-plant `which` (gollum.yaml, 2026-10-14 evening):
    `nominal` the file's `nominal` block, every value its own (the fit where Gollum's flights measured it, the
    literature or the FC's physics where not); `legacy` the set every run flew before it: the file's `legacy`
    airframe and battery, the stack's thrust_map_exp as the plant's exponent, params.yaml's MODEL_TAU_A and
    MODEL_DZ, the drag's `high` end, the dump's bat_capacity. A file without a `nominal` block (the format
    before) is its legacy set. --sim-drag high|low then replaces the set's drag, in either."""
    if which not in PLANT_SETS:
        raise SystemExit(f"bundle: --sim-plant {which}: the sets are {PLANT_SETS}")
    kq_v5 = float(params.get("MODEL_KQ"))
    if which == "nominal" and "nominal" in pf:
        own = {k: float(v) for k, v in pf["nominal"].items()}
        missing = [k for k in PLANT_OWN if k not in own]
        if missing:
            raise SystemExit(f"bundle: the plant file's `nominal` lacks {missing}")
    else:
        leg = pf.get("legacy", pf)
        own = dict({k: float(v) for k, v in dict(leg["airframe"], **leg["battery"]).items()},
                   thrust_exp=float(a.thrust_map_exp), motor_tau_s=float(params.get("MODEL_TAU_A")),
                   drag_dz=float(params.get("MODEL_DZ")), capacity_ah=float(dump_capacity_ah),
                   **_drag_end(pf, "high", kq_v5))
    if getattr(a, "sim_drag", None):
        own.update(_drag_end(pf, a.sim_drag, kq_v5))
    return own


# the plant's extra effects (quad_plant.hpp Realism, gollum.yaml `realism`), each its own switch
REALISM_TERMS = ("rotor_drag", "inflow", "ground_effect", "spool", "rotor_inertia", "rc_smoothing", "fc_filters",
                 "iterm_relax", "throttle_boost")


def realism_set(pf, names):
    """The bundle's sim.plant.realism for `names` (a comma-separated string or a list; `all`; empty/`none` = None, the plant
    before the terms existed): every parameter of the plant file's `realism.params`, the named switches true and the rest
    false. An unknown name, or a plant file without a `realism` block, is an error."""
    if isinstance(names, str):
        names = [x.strip() for x in names.split(",") if x.strip()]
    names = list(names or [])
    if not names or names == ["none"]:
        return None
    if names == ["all"]:
        names = list(REALISM_TERMS)
    bad = [n for n in names if n not in REALISM_TERMS]
    if bad:
        raise SystemExit(f"bundle: --sim-realism {bad}: the terms are {REALISM_TERMS}, `all` or `none`")
    block = (pf.get("realism") or {}).get("params")
    if not block:
        raise SystemExit("bundle: --sim-realism: the plant file has no `realism.params` block")
    return dict({k: float(v) for k, v in block.items()}, **{t: (t in names) for t in REALISM_TERMS})


DIST_TYPES = ("uniform", "loguniform", "scale", "fixed")


def plant_distribution(drone="gollum", path=None):
    """The plant file's `distribution` block, checked, for a robustness study's sampler: {name: dict(type, range,
    bundle_key, source, with, nominal)}. `range` is [lo, hi] (a factor on the bundle's own value for `scale`, None
    for `fixed`); `nominal` the `nominal` set's value (1.0 for `scale`); `bundle_key` the dotted key patch_bundle.py
    sets (KEY=VALUE, or KEY*=FACTOR for `scale`). Raises on an unknown type, a range not lo < hi, a nominal outside
    its range, or a `with` naming no entry."""
    import yaml
    with open(path or os.path.join(HERE, "plant", f"{drone}.yaml"), encoding="utf-8") as f:
        pf = yaml.safe_load(f)
    nom, out = pf.get("nominal", {}), {}
    for name, e in (pf.get("distribution") or {}).items():
        t = e.get("type")
        if t not in DIST_TYPES:
            raise ValueError(f"{drone}.yaml distribution {name}: type {t!r} is not one of {DIST_TYPES}")
        rng = None if t == "fixed" else [float(x) for x in e["range"]]
        n = 1.0 if t == "scale" else (float(nom[name]) if name in nom else None)
        if rng is not None and not (rng[0] < rng[1] and (n is None or rng[0] <= n <= rng[1])):
            raise ValueError(f"{drone}.yaml distribution {name}: range {rng} with the nominal {n}")
        if t == "loguniform" and rng[0] <= 0.0:
            raise ValueError(f"{drone}.yaml distribution {name}: loguniform needs a positive range, {rng}")
        out[name] = dict(type=t, range=rng, bundle_key=str(e["bundle_key"]), source=str(e.get("source", "")),
                         with_=e.get("with"), nominal=n)
    for name, e in out.items():
        if e["with_"] is not None and e["with_"] not in out:
            raise ValueError(f"{drone}.yaml distribution {name}: `with: {e['with_']}` names no entry")
    return out


def _fc_dump(a):
    """(path, how) of the FC dump this bundle reads -- named (--fc-dump, a run yaml's fc_dump:) or the drone's
    only one -- or (None, None); two or more with none named is a SystemExit listing them. Once per bundle."""
    cached = getattr(a, "_fc_dump_resolved", None)
    if cached is None:
        from seqlib.link import FcDumpError, resolve_fc_dump
        prov = (getattr(a, "config_provenance", {}) or {}).get("fc_dump", "cli")
        try:
            cached = resolve_fc_dump(a.drone, a.fc_dump, explicit_source=f"fc_dump ({prov})")
        except FcDumpError as e:
            raise SystemExit(f"bundle: {e}") from None
        a._fc_dump_resolved = cached
    return cached


def _launch_settings(a, dump, camera_model):
    """The resolved facts every run records in its bundle's `launch_settings` (seqlib/launch_record.py): the drone and where its
    name came from, the calibration file (path, sha256), the FC dump, the serial port. The launch adds its arguments and the nets."""
    from seqlib import launch_record as lr
    from seqlib.consts import DEFAULT_PORT, DEFAULT_PORT_WHY
    out = {"drone": lr.entry(a.drone, getattr(a, "drone_source", "?"))}
    cp = camera_model.provenance()
    if cp["calibration_path"]:
        out["calibration"] = lr.file_entry(cp["calibration_path"], cp["calibration_source"])
        out["calibration"]["sha256_at_import"] = cp["calibration_sha256"]
    else:
        out["calibration"] = lr.entry(None, "DET_CALIB false: the sim pinhole")
    if dump[0] is not None:
        out["fc_dump"] = lr.file_entry(dump[0], dump[1])
    else:
        out["fc_dump"] = lr.entry(None, "none read (the drone has no dump)")
    prov = (getattr(a, "config_provenance", {}) or {}).get("port", "default")
    out["serial_port"] = lr.entry(str(a.port), prov if prov != "default" else DEFAULT_PORT_WHY)
    return out


def _plant(a, params):
    """The simulator's quadcopter for this drone (native/sim/quad_plant.hpp), or None when the
    drone has no plant file (tools/ros2/plant/<drone>.yaml) and the simulator flies its toy.
    The file holds the plant's own numbers (plant_set: its `nominal` set by default); the rest comes from
    where the stack reads it: its own configuration (the hover throttle, v_ref, v_exp, cells) and the FC
    dump PREFLIGHT reads."""
    import yaml
    path = os.path.join(HERE, "plant", f"{a.drone}.yaml") if a.drone else ""
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        pf = yaml.safe_load(f)
    dump, _ = _fc_dump(a)
    if dump is None:
        raise SystemExit(f"bundle: {os.path.relpath(path, REPO)} takes the FC's gains from its dump, "
                         f"and onboard/fc_config/{a.drone}/ has none")
    with open(dump, encoding="utf-8", errors="replace") as f:
        text = f.read()
    g, p, r = _dump_settings(text, int(a.pid_profile))

    def num(d, key, where):
        if key not in d:
            raise SystemExit(f"bundle: {dump} has no `set {key}` in {where}")
        return float(d[key])
    if a.hover_throttle is None or not a.cells:
        raise SystemExit("bundle: the plant needs the drone's hover_throttle and --cells")
    which = getattr(a, "sim_plant", None) or "nominal"
    own = plant_set(pf, which, a, params, num(g, "bat_capacity", "the global settings") / 1000.0)
    # the stack's own: the plant's thrust is anchored at its hover throttle and v_ref (1 g there)
    airframe = dict(own, hover_throttle=float(a.hover_throttle), v_ref=float(a.hover_v_ref or 0.0),
                    v_exp=float(a.hover_v_exp), cells=int(a.cells))
    prof = f"PID profile {a.pid_profile}"
    axes = ("roll", "pitch", "yaw")
    fc = dict(level_limit_deg=num(p, "level_limit", prof), level_strength=num(p, "angle_level_strength", prof),
              p=[num(p, f"p_{x}", prof) for x in axes], i=[num(p, f"i_{x}", prof) for x in axes],
              d=[num(p, f"d_min_{x}", prof) for x in axes],
              min_check=num(g, "min_check", "the global settings"),
              idle=num(g, "dshot_idle_value", "the global settings") / 10000.0,
              yaw_rc_rate=num(r, "yaw_rc_rate", "the active rate profile"),
              yaw_srate=num(r, "yaw_srate", "the active rate profile"),
              yaw_expo=num(r, "yaw_expo", "the active rate profile"))
    fc.update(fc_terms(pf, which, g, p, r, _dump_features(text), num, prof))
    out = dict(file=os.path.relpath(path, REPO), dump=os.path.relpath(dump, REPO), set=which,
               drag_end=str(getattr(a, "sim_drag", None) or ""), airframe=airframe, fc=fc,
               # a real Betaflight in the loop (sim_node fc:=betaflight) applies the dump's chain whatever fc's
               # terms say: QuadPlant::thrust_of_output inverts it (thrust_linear in percent)
               sitl_chain=dict(thr_mid=num(r, "thr_mid", "the active rate profile"),
                               thr_expo=num(r, "thr_expo", "the active rate profile"),
                               thrust_linear=num(p, "thrust_linear", prof)),
               # the plant file's measured-disturbance sets, read by sim_node's `disturbance:=<name>` (off without it)
               disturbance_sets=pf.get("disturbance_sets") or {})
    # the extra effects (2026-10-16): the key exists only when --sim-realism names a term, so a bundle without it is the one before
    realism = realism_set(pf, getattr(a, "sim_realism", "") or "")
    if realism is not None:
        out["realism"] = realism
    return out


def _no_plant(pl):
    """A real launch's bundle carries NO sim.plant (2026-12-08): _plant() reads ~20 simulator-only settings out of the FC dump
    (tpa_mode, dyn_idle_*, thrust_linear, feature AIRMODE ...), so a fresh FC or a new plant file would otherwise raise SystemExit
    on the pad for a value no real flight uses. drone and look fly real hardware; gazebo, sim and replay fly the plant. Plain
    start_sequence options (`bundle.py -- OPTIONS`: the simulators' and the tests' bundles) are not a launch and keep theirs."""
    return bool(pl) and not pl.get("plain") and pl.get("launch") in ("drone", "look")


def _noise_extra(nz):
    """map_fusion.Noise's GPN terms for estimator_node (each key only when on: a bundle without them is the one before)."""
    out = {}
    if nz.map_hv is not None:                       # --gate-map-main-sigma-hv
        out["map_hv"] = [float(nz.map_hv[0]), float(nz.map_hv[1])]
    if nz.bearing_t_floor is not None:              # --gate-map-bearing-floor fixed (with --gate-map-floors measured)
        out["bearing_t_floor"] = float(nz.bearing_t_floor)
    if nz.floors_by_method:                         # --gate-map-floors method
        out["floors_by_method"] = {str(k): [float(v[0]), float(v[1])] for k, v in nz.floors_by_method.items()}
    if nz.floors_by_prefix:                         # --gate-map-v3-floors measured: [prefix, [r, t]], longest prefix first
        out["floors_by_prefix"] = [[str(k), [float(v[0]), float(v[1])]] for k, v in nz.floors_by_prefix.items()]
    if nz.row_cov:                                  # --gate-map-row-cov
        out["row_cov"] = True
    return out


def _settings_extra(a):
    """MapFusion's GPN keyword arguments for estimator_node (seqlib.map_noise.map_kwargs, the same ones start_map passes;
    view_corr is in the settings already). Each key only when on."""
    from seqlib.map_noise import map_kwargs
    out = {}
    for k, v in map_kwargs(a).items():
        if k == "view_corr":
            continue
        if k == "view_rho":                  # estimator_node reads the three as view_rho_peak / _deg / _lnr
            out.update(view_rho_peak=float(v[0]), view_rho_deg=float(v[1]), view_rho_lnr=float(v[2]),
                       view_rho_floor=float(v[3]) if len(v) > 3 else 0.0)
            continue
        out[k] = [float(x) for x in v] if k == "map_sigma_hv" else (str(v) if isinstance(v, str) else v)
    return out


def make(argv, pl=None):
    """The bundle (a dict) for a start_sequence command line. `pl`: the launch's plan (seqlib.run_file.plan) whose resolution --
    the run file's content, every launch argument, the node parameters, the transport, the overrides -- is written into the bundle;
    without one the plan of these options with no detector mode is made here (a bundle for the options as given)."""
    import numpy as np
    import params
    from seqlib.args import course_gain_kwargs, parse_args

    a = parse_args(list(argv))
    # after the parse, as start_sequence does: these modules read their parameters at import
    import eskf15
    import map_fusion
    import camera_model
    import course_path
    import hover_controller as hc
    from seqlib import core_cfg
    from seqlib.geometry import ImuAxes
    from seqlib.map_noise import map_gates, map_noise
    from seqlib.consts import ACC_1G, G, GYRO_PER_DPS, PAD_UPDATE_MIN_DT
    from seqlib.link import Poller
    import msp as mspmod
    from seqlib import run_file
    if pl is None:
        pl = run_file.plan(args=" ".join(shlex.quote(str(x)) for x in argv), mode_default="")
    b = {"argv": list(argv), "drone": a.drone or ""}
    b.update(run_file.sections_for_bundle(pl))

    # ---- the sequencer -------------------------------------------------------------------
    seq = core_cfg.sequencer(a)
    seq.update(runs_dir=os.path.expanduser(a.runs_dir), preroll_s=float(a.preroll_s), console=str(a.console),
               service=bool(a.service), max_flights=int(a.max_flights or 0), max_session_s=float(a.max_session_s),
               spawn_yaw_deg=float(a.spawn_yaw_deg), override_mask=int(a.override_mask),
               alt_source=str(a.alt_source), baro_alpha=float(a.baro_alpha), baro_beta=float(a.baro_beta))
    if run_file.gsc_process(pl["launch_args"]):
        seq["gsc_process"] = True                       # PREFLIGHT waits for gsc_node's /vision/gsc_status
    if getattr(a, "course_se3_allow_inverted", False):
        seq["course_allow_inverted"] = True             # keeps normal max_tilt_deg outside COURSE; SO(3) flip guard during COURSE
    # the override mask and the aux table (PREFLIGHT's check): read here, where the dump is
    from seqlib.link import angle_with_override, check_override_config, parse_aux, read_dump_config, runaway_takeoff_problem
    cfg, with_ov, text, dump_path = None, False, None, None
    if a.fake:
        from seqlib.fakes import FakeLink
        text = FakeLink(mask=a.override_mask if a.fake_mask is None else a.fake_mask,
                        angle_mode=a.fake_angle if a.fc_mode == "angle" else "off").cli_config()
        src = ""
    elif a.mask_check == "dump":
        path, _ = _fc_dump(a)
        dump_path = path
        if path is None:
            cfg = (False, f"no fc_config/{a.drone or '<drone>'}/*/dump_all.txt: "
                          "msp/fc_override_mask.py N dumps the FC there (or fc_backup.py, copied in)")
        else:
            text, src = read_dump_config(path), f" (from {path})"
    if text is not None:
        aux = parse_aux(text[1])
        ok, detail = check_override_config(text[0], aux, a.override_mask)
        if ok and not a.fake and dump_path is not None and (
            getattr(a, "course_se3_allow_inverted", False) or getattr(a, "course_se3_tilt_pri", False)
        ):
            rt_why = runaway_takeoff_problem(dump_path)
            if rt_why:
                ok, detail = False, f"{detail}; {rt_why}"
        cfg, with_ov = (ok, detail + src), bool(angle_with_override(aux))
    seq["override_cfg"] = None if cfg is None else [bool(cfg[0]), str(cfg[1])]
    seq["angle_with_override"] = with_ov
    b["seq"] = seq

    # ---- the FC link -----------------------------------------------------------------------
    hz = dict(Poller.DEFAULT_HZ, **(a.poll_hz or {}))
    # a dry run (props off) passes through the airborne phases: the transmitter itself then never goes above idle, whoever commands it
    idle = float(a.idle_throttle)
    b["fc"] = dict(port=str(a.port), baud=int(a.baud), poll_hz=hz, rc_hz=float(a.rc_hz),
                   max_throttle=idle if a.dry_run else float(a.max_throttle), cmd_timeout_s=float(a.cmd_timeout_s),
                   stall_s=float(a.stall_s if a.fc_mode == "angle" else a.rate_stall_s),
                   guard_throttle=idle if a.dry_run else max(idle, float(a.hover_throttle or 0.0) - 0.05),
                   box_names={int(k): str(v) for k, v in mspmod.BOX_PERMANENT_NAMES.items()})

    # ---- the estimator and the fusion ---------------------------------------------------------
    m = eskf15
    eskf = dict(
        cfg=dict(DT_MAX=m.DT_MAX, AB_SANITY=m.AB_SANITY, REST_W=m.REST_W, REST_A=m.REST_A, REST_HOLD_S=m.REST_HOLD_S,
                 REWIND_BUF_S=m.REWIND_BUF_S, SIGMA_ZUPT=m.SIGMA_ZUPT, SIGMA_LVL=m.SIGMA_LVL, SIGMA_GB=m.SIGMA_GB,
                 SIGMA_AB0=m.SIGMA_AB0, CHI2_95={int(k): float(v) for k, v in m.CHI2_95.items()},
                 CHI2_999={int(k): float(v) for k, v in m.CHI2_999.items()}),
        orch=dict(CAPTS_BATCH=bool(m.CAPTS_BATCH), G_FROM_SEED=bool(m.G_FROM_SEED), G_SEED_TOL=float(m.G_SEED_TOL),
                  LEVEL_FC_MIN_DT=float(m.LEVEL_FC_MIN_DT), LEVEL_FC_SIGMA_DEG=float(m.LEVEL_FC_SIGMA_DEG),
                  LEVEL_FC_IN_FLIGHT=bool(m.LEVEL_FC_IN_FLIGHT),
                  LM_ATT_COUPLE=float(m.LM_ATT_COUPLE), R5_HONEST_ALONG_GATE=bool(m.R5_HONEST_ALONG_GATE),
                  R5_ALONG_GATE_CHI2=float(m.R5_ALONG_GATE_CHI2), G_NED=m.G_NED),
        P0_sigma=[m.SIGMA_P0] * 3 + [m.SIGMA_V0] * 3 + [m.SIGMA_RP0, m.SIGMA_RP0, m.SIGMA_Y0] + [m.SIGMA_AB0] * 3
        + [float(a.sigma_wb0) if a.sigma_wb0 is not None else m.SIGMA_WB0] * 3,
        sigma_a=m.SIGMA_A, sigma_w=m.SIGMA_W, sigma_aw=m.SIGMA_AW, sigma_ww=m.SIGMA_WW, sigma_prw=m.SIGMA_PRW,
        sigma_prw_z_scale=m.SIGMA_PRW_Z_SCALE, sigma_aw_z_scale=m.SIGMA_AW_Z_SCALE,
        sigma_ab0_z_scale=m.SIGMA_AB0_Z_SCALE,
        accel_scale=np.asarray(a.accel_scale, float) if a.accel_scale is not None else m.ACCEL_SCALE,
        gyro_scale=m.GYRO_SCALE, spawn_yaw=math.radians(a.spawn_yaw_deg))
    nz, rl = map_noise(a), map_fusion.Reloc()
    est = dict(
        axes=ImuAxes(a.imu_axes).m, eskf=eskf,
        consts=dict(G=float(G), ACC_1G=float(ACC_1G), GYRO_PER_DPS=float(GYRO_PER_DPS),
                    PAD_UPDATE_MIN_DT=float(PAD_UPDATE_MIN_DT)),
        gate_map=bool(a.gate_map), gate_source=str(a.gate_source),
        gates=[dict(gate_id=int(g["gate_id"]), label=str(g["label"]), p=g["p"], axis=g["axis"])
               for g in map_gates(a)],      # --gate-map-file (survey, what flew, by default)
        noise=dict(k_r=nz.k_r, r_floor=nz.r_floor, k_t=nz.k_t, t_floor=nz.t_floor, map_sigma=nz.map_sigma,
                   bearing_sigma_r=nz.bearing_sigma_r, bearing_t_scale=nz.bearing_t_scale,
                   normal_sigma_deg=nz.normal_sigma_deg, fit_sigma=bool(nz.fit_sigma), px_safety=nz.px_safety,
                   pose_cov=bool(nz.pose_cov), cov_scale=nz.cov_scale, cov_floor_m=nz.cov_floor_m,
                   cov_map_sigma=nz.cov_map_sigma, cov_normal_floor_deg=nz.cov_normal_floor_deg,
                   **_noise_extra(nz)),
        reloc=dict(tol_m=rl.tol_m, heading=rl.heading, window_s=rl.window_s, drift_mps=rl.drift_mps,
                   n_snap=int(rl.n_snap), prior_k=rl.prior_k, yaw_from_filter=bool(rl.yaw_from_filter)),
        # StartSequence.start_map's MapFusion(...): the keyword arguments it passes, the rest the defaults
        settings=dict(att_couple=float(a.gate_map_att_couple), tau_c=float(a.gate_map_tau_c),
                      view_corr=bool(a.gate_map_view_corr), assoc_conf=0.99, assoc_margin=5.0,
                      assoc_normal_deg=8.0, bearing_margin=10.0, normal_tilt_max_deg=20.0,
                      lost_sigma_m=float(a.gate_map_lost_sigma), joint=True, bearing_only=True,
                      snap=a.gate_map_reloc == "snap", sigma_p0=0.5, sigma_v0=1.0, max_cands=3, max_joint=4,
                      normal_max_range_m=6.0, sigma_y0=float(m.SIGMA_Y0),
                      bearing_range_ratio=float(a.gate_map_bearing_range_ratio),
                      **_settings_extra(a)),
        cam_offset=camera_model.CAM_OFFSET_BODY, host=core_cfg.fusion(a),
        att_source_fc=a.att_source == "fc", cam_dt_s=float(a.cam_dt_ms) * 1e-3)
    b["est"] = est

    # ---- guidance ---------------------------------------------------------------------------------
    signs = (tuple(float(x) for x in a.stick_signs) + (1.0, 1.0, 1.0))[:3]
    law = dict(angle=a.fc_mode == "angle", att_kp=float(a.att_kp), max_rate_dps=float(a.max_rate_dps), stick_signs=signs)
    for k in ("max_throttle", "hover_throttle", "thr_band", "idle_throttle", "liftoff_m", "alt_kp", "alt_kd",
              "alt_i_band_m", "alt_ki_level", "alt_i_max", "thr_slew"):
        law[k] = float(getattr(a, k))
    g = dict(cfg=core_cfg.guidance(a), law=law, law_name=str(a.law), hover_alt=float(a.hover_alt), rate_stall_s=float(a.rate_stall_s),
             has_hover=a.law in ("hover", "course") and a.hover_throttle is not None, hold=str(a.hold),
             # the rate curves the hover law falls back to when the FC's MSP_RC_TUNING cannot be read
             default_curves=[[55, 75, 0], [55, 75, 0], [57, 70, 0]])
    if getattr(a, "face_init_gate", False):
        init_label = str(a.gate_map_init_gate)
        match = next((x for x in est["gates"] if str(x["label"]) == init_label), None)
        if match is None:
            raise SystemExit(f"bundle: --face-init-gate: init gate {init_label!r} not found in map gates "
                             f"{[x['label'] for x in est['gates']]}")
        g["cfg"]["face_target_ne"] = [float(match["p"][0]), float(match["p"][1])]
    if g["has_hover"]:
        hg = hc.HoverGains.from_args(a)
        g["hover_gains"] = {k: float(getattr(hg, k)) for k in (
            "pos_kp", "pos_kd", "pos_ki", "pos_err_max", "pos_int_max", "tilt_max", "tilt_slew", "att_kp", "att_kd",
            "yaw_kp", "rate_max", "yaw_rate_max", "ang_accel_max", "rate_tau", "hover_throttle", "idle_throttle",
            "max_throttle", "alt_kp", "alt_kd", "alt_ki", "alt_int_max", "thr_slew", "thr_floor_frac", "tilt_comp_max")}
    g["circle"] = dict(radius=float(a.circle_radius), speed=float(a.circle_speed), laps=float(a.circle_laps),
                       direction=1.0 if a.circle_dir == "right" else -1.0, ramp_s=float(a.circle_ramp_s),
                       yaw=str(a.circle_yaw), mode=str(a.circle_mode),
                       centre_bearing=None if a.circle_centre is None else float(hc.CENTRE_BEARINGS[a.circle_centre]))
    g["sysid"] = dict(arm=str(a.sysid_arm or ""), bearing=float(hc.SYSID_BEARINGS[a.sysid_arm]) if a.sysid_arm else 0.0,
                      step_m=float(a.sysid_step_m), hold_s=float(a.sysid_hold_s), reps=int(a.sysid_reps))
    if a.law == "course":
        import geo_tracker
        from seqlib.args import load_speed_table
        from aigp.registry import YAW_SOURCES
        race = course_path.race_path(a.course_knots)
        gains = geo_tracker.GeoGains(
            cruise=a.course_cruise, tilt_max=math.radians(a.course_tilt_max_deg),
            att_slew=math.radians(a.course_att_slew_dps), e_v_max=a.course_ev_max, a_z_lim=a.course_az_max,
            yaw_mode=a.course_yaw, k_yaw_ff=YAW_SOURCES.get(a.course_yaw).feed_forward,
            yaw_handoff_s=a.course_yaw_handoff_s, yaw_handoff_rate=math.radians(a.course_yaw_dps),
            # se3 is the guidance node's own (course.se3 below): the pq1 gains ride along unread
            law="pq1" if a.course_law == "se3" else a.course_law,
            ohio_terms=tuple(t for t in a.course_ohio_terms.split(",") if t),
            yaw_accel_max=(math.radians(a.course_yaw_accel_dps2) if a.course_yaw_accel_dps2 > 0 else float("nan")),
            **course_gain_kwargs(a))
        geo_tracker.make_course_law(course_path.CoursePath([0.0, 0.0, -1.0], race, course_map=a.course_files["map"]),
                                    gains)   # an unknown law raises here
        plan_tables = None
        plan_file = getattr(YAW_SOURCES.get(a.course_yaw), "plan_file", None)
        if plan_file:
            # the plan's own tables, for guidance_node (2026-10-14; the nodes did not load plans before):
            # the file start_sequence would read, and its knots check
            import yaw_plan
            plan_file = a.yaw_plan or yaw_plan.plan_path(plan_file, a.course_knots)
            plan = yaw_plan.load(plan_file)
            if plan.knots != a.course_knots:
                raise SystemExit(f"bundle: --course-yaw {a.course_yaw}: {os.path.basename(plan_file)} was planned on the "
                                 f"{plan.knots!r} spline and --course-knots is {a.course_knots!r}")
            plan_tables = dict(file=os.path.relpath(plan_file, REPO), s_race0=float(plan.s_race0),
                               v_ref_mps=float(plan.v_ref_mps), rate_dps=float(plan.rate_dps), knots=str(plan.knots),
                               s=[float(x) for x in plan._s], yaw=[float(x) for x in plan._yaw],
                               primary=[None if x is None else str(x) for x in plan._primary])
        gates = json.load(open(a.course_files["map"]))["gates"]      # the run's course's map (seqlib/course.py; PQ1: course_map_pq1.json)
        g["course"] = dict(
            race=dict(pts=race.pts, T=race.T, dT=race.dT, s=race.s, s_knot=race.s_knot, length=float(race.length),
                      knots=[dict(name=str(k["name"]), gate_id=int(k["gate_id"]) if "gate_id" in k else -1,
                                  pos_ned=k.get("pos_ned", [0.0, 0.0, 0.0])) for k in race.knots]),
            gates=[dict(gate_id=int(x["gate_id"]), lap=int(x["lap"]), lap_gate=str(x["lap_gate"]),
                        opening_centre_ned=x["opening_centre_ned"], through_axis_ned=x["through_axis_ned"]) for x in gates],
            gains={k: getattr(gains, k) for k in (
                "kx", "kv", "ki", "a_int_max", "tilt_max", "att_slew", "e_x_max", "e_v_max", "a_z_lim", "a_z_min",
                "a_z_max", "cruise", "v_min", "speed_rate", "a_lat_max", "a_stop", "curv_preview_m", "max_lead",
                "lead_ramp_s", "ff_acc_max", "yaw_horizon_m", "kyaw", "yaw_rate_max", "k_yaw_ff", "yaw_gate_release_m",
                "yaw_handoff_s", "yaw_handoff_rate", "yaw_handoff_within_m", "k_att", "k_ff", "ff_tau", "k_damp",
                "rate_max", "ang_accel_max", "rate_tau", "cos_tilt_floor", "thrust_min", "thrust_max",
                "state_predict_s", "tilt_vector", "law", "ff_lead_s", "ff_lead_thr_s", "att_lead_s", "drag_dx", "drag_dy", "drag_kq",
                "drag_dz", "yaw_flat", "yaw_accel_max", "catchup_v")},
            # --course-law ohio's terms (aigp.registry.OHIO_TERM_NAMES); the guidance node refuses an unknown one
            **({"ohio_terms": list(gains.ohio_terms)} if gains.law == "ohio" else {}),
            **({"speed_table": load_speed_table(a.course_speed_table)} if getattr(a, "course_speed_table", None) else {}),
            **({"yaw_plan": plan_tables} if plan_tables else {}),
            yaw_mode=str(a.course_yaw), stop_past_m=float(a.course_stop_past_m),
            progress_rule=str(a.course_progress), progress_pass_time_s=float(a.course_progress_pass_time_s),
            stop_after_gate=str(a.course_stop_after_gate or ""),
            law=str(a.course_law))
        if a.course_law == "se3":
            w_max_dps = float(getattr(a, "course_se3_w_max_dps", 300.0))
            drag_kq = float(getattr(a, "course_se3_drag_kq", 0.0))
            ex_max = float(getattr(a, "course_se3_ex_max", 0.5))
            ev_max = float(getattr(a, "course_se3_ev_max", 1.0))
            int_sigma = float(getattr(a, "course_se3_int_sigma", 2.5))
            tilt_pri = bool(getattr(a, "course_se3_tilt_pri", False))
            allow_inv = bool(getattr(a, "course_se3_allow_inverted", False))
            tilt_dev_max_deg = float(getattr(a, "course_se3_tilt_dev_max_deg", 45.0))
            g["course"]["se3"] = dict(table=os.path.abspath(os.path.expanduser(a.course_se3_table)),
                                      heading=str(a.course_se3_heading),      # table | face_gate (the table above is already its)
                                      predict_s=float(a.course_se3_predict_s),
                                      tilt_max=math.radians(a.course_se3_tilt_max_deg),
                                      **({"w_max_dps": w_max_dps} if w_max_dps != 300.0 else {}),
                                      drag=[float(x) for x in a.course_se3_drag],
                                      **({"drag_kq": drag_kq} if drag_kq != 0.0 else {}),
                                      **({"e_x_max": ex_max} if ex_max != 0.5 else {}),
                                      **({"e_v_max": ev_max} if ev_max != 1.0 else {}),
                                      **({"sigma": int_sigma} if int_sigma != 2.5 else {}),
                                      **({"tilt_prioritized": True} if tilt_pri else {}),
                                      **({"allow_inverted": True} if allow_inv else {}),
                                      **({"tilt_dev_max_deg": tilt_dev_max_deg} if tilt_dev_max_deg != 45.0 else {}),
                                      k_yaw=float(a.course_se3_k_yaw),
                                      kp=[float(x) for x in a.course_se3_kp], kv=[float(x) for x in a.course_se3_kv],
                                      ki=[float(x) for x in a.course_se3_ki], kr=float(a.course_se3_kr),
                                      ff_lead_s=float(a.course_se3_ff_lead_s),
                                      ff_lead_yaw_s=float(a.course_se3_ff_lead_yaw_s),
                                      ff_lead_thrust_s=float(a.course_se3_ff_lead_thrust_s))
    b["guidance"] = g
    if getattr(a, "camera_tilt_planned_deg", None) is not None:
        # the heading table's planned camera tilt, recorded with the table it picked (and its hash) and the pad's tolerance
        from seqlib import tilt_tables
        b["camera_tilt"] = dict(planned_deg=float(a.camera_tilt_planned_deg), pad_tol_deg=float(a.pad_tilt_tol_deg),
                                table=os.path.abspath(os.path.expanduser(a.course_se3_table)),
                                table_sha256=tilt_tables.table_sha256(os.path.expanduser(a.course_se3_table)))

    # ---- the simulator (--fake's toy plant and scripted pilot, as the sim node's defaults) -------
    drop = getattr(a, "fake_vision_drop", None)
    b["sim"] = dict(hover_throttle=float(a.fake_hover_throttle), thrust_map_exp=float(a.thrust_map_exp),
                    pilot=str(a.fake_pilot), tilt_s=float(a.fake_tilt_s or 0.0),
                    mask=int(a.override_mask if a.fake_mask is None else a.fake_mask),
                    vision="map" if (a.gate_source != "none" and a.gate_map) else "none",
                    vision_drop=[] if drop is None else [float(drop[0]), float(drop[1])],
                    # the quadcopter, when the drone has a plant file and a simulator will fly it; else the simulator's toy
                    plant=None if _no_plant(pl) else _plant(a, params),
                    # the gates' frames as built (taped 2026-09-16: 2.69875 m outside, a 1.4986 m
                    # opening) and as drawn: Gazebo's world and the plant's strikes use these
                    gate=dict(outer=2.69875, inner=1.4986, depth=0.10),
                    real_time_factor=float(a.sim_rtf))
    if _no_plant(pl):
        # the key exists only when a launch's bundle dropped it, so every simulator bundle is the one before, byte for byte
        b["sim"]["plant_note"] = (f"no plant: the {pl.get('launch')} launch flies real hardware; tools/ros2/plant/<drone>.yaml is the "
                                  "simulator's quadcopter and is read for gazebo, sim and replay only")

    # ---- vision: the camera and the gate detector; the camera alone on a drone that records it and fuses no gate ----------------
    if a.gate_source == "camera":
        b["vision"] = _vision(a, params)
    elif a.camera != "off" and not a.fake:
        b["vision"] = _camera(a)

    # ---- the logger, and every parameter with its source ------------------------------------------
    b["log"] = dict(runs_dir=os.path.expanduser(a.runs_dir), preroll_s=float(a.preroll_s))
    b["params"] = {k: v for k, v in params.snapshot().items()} if hasattr(params, "snapshot") else {}
    b["provenance"] = dict(config=dict(getattr(a, "config_provenance", {})), params=getattr(a, "params_provenance", {}))
    dmo = b.get("detector_mode_options") or {}
    for o in [*(dmo.get("options") or []), *([dmo["run_config"]] if dmo.get("run_config") else [])]:
        # an option the detector mode added is `cli` to the parser, but nobody typed it: the record says who did
        key = o.get("key") or "run_config"
        if o.get("injected") and b["provenance"]["config"].get(key) == "cli":
            b["provenance"]["config"][key] = o["source"]
    b["launch_settings"] = _launch_settings(a, _fc_dump(a), camera_model)
    # the accelerometer lead must fit the FC's filter (seqlib/link.py acc_lag_problem): refused here, so no launch flies a mismatch
    from seqlib.link import acc_lag_problem
    why = acc_lag_problem(_fc_dump(a)[0], params.get("ESKF15_ACC_LAG_S"))
    if why:
        raise SystemExit(f"bundle: {why}")
    # ONE COURSE (seqlib/course.py, 2026-12-06): the course and the sha256 of every file of it this run flies, and the bundle's own
    # gates, spline and table judged against it -- the same judgement the drone launch makes of a bundle it is given
    from seqlib import course as course_mod
    se3 = a.law == "course" and a.course_law == "se3"
    b["course"] = course_mod.record(dict(course=a.course_def, map=a.course_files["map"], fusion_map=a.course_files["fusion_map"],
                                         knots=a.course_files["knots"], table=a.course_se3_table if se3 else None,
                                         table_sha256=a.course_files.get("table_sha256") if se3 else None))
    b = _plain(b)
    try:
        course_mod.check_bundle(b)
    except course_mod.CourseError as e:
        raise SystemExit(f"bundle: course {a.course}: {e}")
    return b


def _camera(a):
    """The `vision` section's camera, as image_source_node reads it."""
    import sysid_logger as slog
    cam = slog.flight_camera(a.camera_cfg, a.camera_fps)     # the one definition (manual_flight.py records with it too)
    cam.update(tap=True, tap_width=int(a.gate_tap_width), test_source=a.camera == "test")
    return dict(camera=cam, tap_width=int(a.gate_tap_width), cam_dt_s=float(a.cam_dt_ms) * 1e-3)


def _vision(a, params):
    """The `vision` section: the camera's configuration as start_sequence._start_camera resolves
    it, and the detector's as its worker would load it -- in an interpreter of its own, holding
    the flight's parameter layers plus the tap width the intrinsics scale to (vision_cfg.py)."""
    import subprocess
    rows = [list(r) for r in params.export()]
    from seqlib.map_noise import worker_rows
    rows += worker_rows(a, params)               # --gate-map-pose-cov: the C++ detector annotates each sighting
    if a.gate_tap_width > 0:
        rows.append(["DET_CALIB_FRAME_W", float(int(a.gate_tap_width)), "derived: --gate-tap-width"])
    r = subprocess.run([sys.executable, "-s", os.path.join(HERE, "vision_cfg.py")], input=json.dumps(rows, default=str),
                       capture_output=True, text=True, cwd=REPO)
    if r.returncode != 0:
        raise SystemExit("bundle: the detector's configuration (tools/ros2/vision_cfg.py) failed:\n" + r.stdout + r.stderr)
    return dict(_camera(a), att_source_fc=a.att_source == "fc", map_mode=bool(a.gate_map),
                detector=json.loads(r.stdout[r.stdout.index("{"):]))


def write(bundle, path):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(bundle, f, indent=1)
        f.write("\n")


def _plan_from_json(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d["launch_args"] = {k: tuple(v) for k, v in d["launch_args"].items()}
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="the bundle file to write")
    ap.add_argument("--run", help="a run file (runs/planned/NAME.yaml, or a path): the drone, profile and every setting of a planned run")
    ap.add_argument("--plan", help="the launch's plan (a JSON file of seqlib.run_file.plan); the launch makes the bundle this way")
    ap.add_argument("--launch", default="drone", help="the launch file whose argument defaults apply (drone | gazebo | replay | ...)")
    ap.add_argument("--set", action="append", default=[], metavar="ARG=VALUE", help="a launch argument as typed on the command line (an override; "
                    "one the launches do not have is refused). --set fly=true: the drone launch's props-on, typed (without it a drone run is a DRY RUN)")
    ap.add_argument("--override", action="append", default=[], metavar="NODE.PARAM=VALUE", help="a node parameter typed on the command line (an override)")
    ap.add_argument("--slot", help="a committed isolation slot of tools/ros2/sim_isolation.yaml (sim40..sim89, slot250..slot259): the run's ROS domain, "
                    "gz-transport partition and Fast DDS port mapping, written into the bundle's `ros`")
    ap.add_argument("--print", action="store_true", dest="show", help="print what the run resolves to (every launch argument and node "
                    "parameter with its source, the transport, the overrides) and write nothing unless --out is given")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="-- then start_sequence.py's options (no --run)")
    a = ap.parse_args()
    if not a.out and not a.show:
        ap.error("--out FILE, or --print")
    from seqlib import run_file
    typed = {}
    for x in a.set:                                    # never ignore a setting silently: a typo or an argument no launch has is refused
        k, eq, v = x.partition("=")
        if not eq or not k.strip():
            ap.error(f"--set {x!r}: write ARG=VALUE")
        k = k.strip()
        if k == "dry_run":
            ap.error("--set dry_run=...: there is no such launch argument. The drone launch is a DRY RUN unless fly:=true is typed "
                     "(--set fly=true here)")
        if k not in run_file.LAUNCH_DEFAULTS:
            ap.error(f"--set {k}=...: not a launch argument (run_file.LAUNCH_DEFAULTS: {', '.join(sorted(run_file.LAUNCH_DEFAULTS))})")
        typed[k] = v
    try:
        if a.plan:
            pl = _plan_from_json(a.plan)
        elif a.run:
            pl = run_file.plan(launch=a.launch, run=a.run, typed=typed, override=a.override)
        else:
            argv = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
            if not argv:
                ap.error("--run FILE, --plan FILE, or -- <start_sequence options>")
            pl = run_file.plan(launch=a.launch, args=" ".join(shlex.quote(x) for x in argv), typed=typed, override=a.override, mode_default="")
    except (run_file.RunFileError, RuntimeError) as e:
        raise SystemExit(f"bundle: {e}") from None
    if a.slot:
        sys.path.insert(0, HERE)
        import sim_isolation
        sl = sim_isolation.slot(a.slot)
        ros = dict(pl["ros"], domain_id=sl["domain_id"], gz_partition=sl["gz_partition"], fastdds_profiles_file=sl["fastdds_profiles_file"])
        ros["source"] = dict(pl["ros"]["source"], domain_id=sl["source"], gz_partition=sl["source"], fastdds_profiles_file=sl["source"])
        pl = dict(pl, ros=ros)
    argv = pl["argv"]
    bundle = make(argv, pl)
    if a.show:
        print(run_file.summary(bundle))
    if a.out:
        write(bundle, a.out)
        print(f"bundle: {a.out} ({os.path.getsize(a.out)} bytes) for {' '.join(argv)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
