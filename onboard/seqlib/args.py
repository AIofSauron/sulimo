"""The command line, the yaml under it, and every cross-check between them.

Pure move out of start_sequence.py (2026-09-20). Order is unchanged and is
correct: dataclass defaults, then autonomy.yaml's `defaults:`, then its
`drones.<name>:`, then the CLI. What is validated HERE -- the stop gate exists,
--fence-up clears --hover-alt, a yaw name is one the registry knows -- is
validated before anything arms.
"""
import argparse
import math
import os
import re
import sys

import numpy as np

from seqlib.consts import (DEFAULT_CONFIG, DEFAULT_PORT, GATE_CENTRE_ABOVE_FLOOR_M,
                           GATE_OPENING_HALF_M, GATE_RING_HALF_M, MASK_WANTED,
                           PAD_SQUARE_MIN_M)
from seqlib.consts import HERE as _ONBOARD
from seqlib import course as course_mod
from seqlib.fakes import FakePilot
from seqlib.geometry import (camera_field, circle_gate_view, course_fence_box,
                             gate_range_window, make_circle)
from seqlib.link import Poller

REPO = os.path.dirname(_ONBOARD)
# The run yamls live beside the code on both sides: <repo>/runs on the laptop,
# ~/runs on the board (REPO is dirname(~/target) = ~ there): sync-drone.sh push
# sends them.
RUNS_DIR = os.path.join(REPO, "runs")

# Never expressible in a yaml, at any layer: props-on is a typed decision every
# time (`fly:=true` on the launch's command line). `fly` is the launch's word for it and
# is not an option at all; `dry_run` is the option it sets. A yaml that carries
# either is a hard error naming the file, rather than a run that quietly flies.
NOT_IN_YAML = ("fly", "dry_run")


# ============================================================ main ==========
def drone_name():
    """the board's ~/.drone_name (the machine identity), or None; parse_args resolves --drone / AIGP_DRONE / this, and fails on none"""
    import drone_identity
    return drone_identity.file_name()


def load_config(path, drone):
    """autonomy.yaml -> (option defaults, camera overrides). `defaults:` then
    `drones.<drone>:` on top; keys are option names with `_`."""
    if not path or not os.path.exists(path):
        return {}, {}, {}
    import yaml
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = dict(cfg.get("defaults") or {})
    per = ((cfg.get("drones") or {}).get(drone) or {}) if drone else {}
    vals = dict(base)
    vals.update(per)
    src = {k: "yaml:defaults" for k in base}
    src.update({k: f"yaml:drones.{drone}" for k in per})
    return vals, dict(cfg.get("camera") or {}), src


class ConfigError(Exception):
    """A yaml layer refused. The message always names the file."""


def _actions_by_dest(ap):
    return {act.dest: act for act in ap._actions if act.dest not in ("help", argparse.SUPPRESS)}


def _convert(conv, value):
    """The option's own `type`, applied as argparse would apply it.

    Scalars AND the elements of an nargs list, because a yaml's `rc_hz: 100` is an
    int while `--rc-hz 100` is a float: same number, different type in meta.json,
    and the two would not compare equal. None and anything already structured (a
    dict for --poll-hz) is left alone.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (list, tuple)):
        return [_convert(conv, v) for v in value]
    if isinstance(value, (str, int, float)):
        return conv(value)
    return value


def normalise_value(ap, path, key, value):
    """One yaml value in the shape the option would have produced from the CLI.

    A yaml is text, a command line is text, and argparse converts one and not the
    other -- `poll_hz: "imu=200,..."` set as a default stays a string and the
    poller gets a string instead of a dict. So the option's own `type` is applied
    to any string here, and its `choices` are checked, which is how a typo lands
    as a refusal naming the file instead of as a flight.
    """
    act = _actions_by_dest(ap).get(key)
    if act is None:
        raise ConfigError(f"{path}: unknown setting {key!r} (keys are start_sequence.py's long "
                          f"options with '_' for '-'; `start_sequence.py --help` lists them)")
    if act.nargs == 0 and isinstance(getattr(act, "const", None), bool):
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: {key} is a switch: write true or false, not {value!r}")
        return value
    if callable(act.type):
        try:
            value = _convert(act.type, value)
        except Exception as e:                        # argparse's own type errors
            raise ConfigError(f"{path}: {key}: {e}") from None
    if act.choices is not None and value not in act.choices:
        raise ConfigError(f"{path}: {key}: {value!r} is not one of "
                          f"{', '.join(repr(c) for c in act.choices)}")
    return value


def run_layer(path, ap, label=None):
    """A profile or attempt yaml -> ({dest: value}, {PARAM_NAME: value}, label).

    Every key is an argparse `dest`, one to one with the flag, so layering is a
    dict.update in dest-space and the launcher never learns what a course is.
    The only key that is not an option is `params:`, a layer over
    flight_client/params.yaml (the same names; parse_args applies it with
    params.override under this file's label). `env:` -- the environment the
    board's command line used to carry -- is REFUSED since 2026-09-21: the
    environment is no longer a source of parameters.
    """
    import yaml
    if not os.path.exists(path):
        raise ConfigError(f"no such run settings file: {path}")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ConfigError(f"{path}: expected a mapping of settings, got {type(cfg).__name__}")
    for k in NOT_IN_YAML:
        if k in cfg:
            raise ConfigError(f"{path}: {k!r} may not be set in a yaml, at any layer: props-on is "
                              f"a typed decision every run (the ROS graph: drone.launch.py ... fly:=true)")
    if "env" in cfg:
        raise ConfigError(f"{path}: `env:` is no longer read: use params: (the same names, every one a key of "
                          f"flight_client/params.yaml). The environment stopped being a source of parameters on "
                          f"2026-09-21 -- it beat every yaml and was recorded nowhere")
    # `launch:` -- the ROS launch's choices for this flight (seqlib/launch_keys.py: detector_mode, ml_gsc_combined, the GSC net
    # and solver, the self-check). The launch files read it; start_sequence flies no ROS graph, so here it is only checked
    from seqlib import launch_keys
    try:
        launch_keys.check_section(path, cfg.pop("launch", None))
    except launch_keys.LaunchKeyError as e:
        raise ConfigError(str(e)) from None
    # `node_params:` and `ros:` -- the ROS graph's per-node parameters and its transport (seqlib/run_file.py): checked here, read by the launch
    from seqlib import run_file
    try:
        run_file.check_node_params(path, cfg.pop("node_params", None))
        run_file.check_ros(path, cfg.pop("ros", None))
    except run_file.RunFileError as e:
        raise ConfigError(str(e)) from None
    prm = cfg.pop("params", None) or {}
    if not isinstance(prm, dict):
        raise ConfigError(f"{path}: params must be a mapping of NAME: value")
    import params
    for k in prm:
        try:
            params.default(k)                  # unknown name -> ParamError, with the near misses
        except params.ParamError as e:
            raise ConfigError(f"{path}: params: {e}") from None
    vals = {k: normalise_value(ap, path, k, v) for k, v in cfg.items()}
    return vals, {str(k): v for k, v in prm.items()}, label or _label(path)


def _label(path):
    """How a file names itself in config_provenance: runs/course.yaml, not an
    absolute board path, so a run's provenance reads the same on both sides."""
    try:
        rel = os.path.relpath(os.path.abspath(path), RUNS_DIR)
    except ValueError:                                # different drive on Windows
        return path
    if rel.startswith(".."):
        return path.replace("\\", "/")
    return "runs/" + rel.replace("\\", "/")


def profile_path(name):
    """`course` -> <runs>/course.yaml; a path (or a name with a separator or a
    suffix) is taken as written, then as relative to runs/."""
    return _runs_path(name, "profile")


def run_file_path(name):
    """a planned run file (--run-file): runs/<name>.yaml for a bare name, else the path as written"""
    return _runs_path(name, "run file")


def attempt_path(name):
    """`attempts/2026-09-21_pm/run1` -> <runs>/attempts/2026-09-21_pm/run1.yaml.
    The caller resolves the session (the board has no clock) and passes
    the path, so this only has to find what it is given."""
    return _runs_path(name, "run config")


def _runs_path(name, what):
    if not name:
        raise ConfigError(f"empty {what} name")
    cand = name if name.endswith((".yaml", ".yml")) else name + ".yaml"
    # a bare name is runs/<name>; only a name with a directory part (or an absolute path) is an explicit path, taken as written
    # (relative to the current directory) -- a stray file in the current directory never shadows runs/ (2026-11-20).
    # A relative explicit name is looked for under the repository too, last, so a run resolves from any working directory
    # (seqlib/launch_keys.py:runs_path does the same, for the same reason)
    explicit = os.path.isabs(cand) or os.sep in cand or "/" in cand or cand.startswith("~")
    tried = (os.path.expanduser(cand), os.path.join(RUNS_DIR, cand)) if explicit else (os.path.join(RUNS_DIR, cand),)
    if explicit and not os.path.isabs(cand) and not cand.startswith("~"):
        tried += (os.path.join(REPO, cand),)
    for p in tried:
        if os.path.exists(p):
            return os.path.abspath(p)
    raise ConfigError(f"no {what} {name!r}: looked for " + ", ".join(os.path.abspath(p) for p in tried))


def config_json(a):
    """The resolved configuration, as JSON on one stream.

    --print-config prints this and exits; a caller reads it back with the stdlib json
    module (never PyYAML -- FIELD_TRAPS section 9: the MSYS python Git Bash finds
    has none). It is the same content meta.json carries for a real run, so what the
    caller checked and what the flight recorded cannot disagree.
    """
    import json
    skip = ("camera_cfg", "config_provenance", "params_snapshot", "params_provenance", "run_params")
    return json.dumps({"drone": a.drone,
                       "config": a.config_used,
                       "profile": a.profile_used,
                       "run_config": a.run_config_used,
                       "run_file": getattr(a, "run_file_used", None),
                       "args": {k: v for k, v in sorted(vars(a).items()) if k not in skip},
                       "params": dict(getattr(a, "run_params", {}) or {}),
                       "provenance": a.config_provenance,
                       "params_provenance": dict(getattr(a, "params_provenance", {}) or {}),
                       "params_snapshot": dict(getattr(a, "params_snapshot", {}) or {})},
                      indent=2, sort_keys=True, default=str)


# The course law's tunable numbers: argparse dest -> (geo_tracker.GeoGains field, index into
# it or None for a scalar). ONE declared list: start_sequence.py and
# tools/replay/controller_shadow.py both build their GeoGains through course_gain_kwargs(),
# so a gain cannot be a flag on the board and a literal in the replay. Until 2026-09-21 kx and
# kv were literals in GeoGains and no flag reached them: --pos-kp tunes the HOVER law only, so
# 0164-0166's "kp 1.5" flew the same course law as 0160.
COURSE_GAIN_DESTS = {
    "course_kx_xy": ("kx", (0, 1)), "course_kx_z": ("kx", (2,)),
    "course_kv_xy": ("kv", (0, 1)), "course_kv_z": ("kv", (2,)),
    "course_ki_xy": ("ki", (0, 1)), "course_ki_z": ("ki", (2,)),
    "course_int_max_xy": ("a_int_max", (0, 1)), "course_int_max_z": ("a_int_max", (2,)),
    "course_ex_max": ("e_x_max", None),
    "course_catchup_v": ("catchup_v", None),
    "course_a_lat_max": ("a_lat_max", None),
    "course_a_stop": ("a_stop", None),
    "course_speed_rate": ("speed_rate", None),
    "course_max_lead": ("max_lead", None),
    "course_k_att": ("k_att", None),
    "course_k_damp": ("k_damp", None),
    # three GeoGains literals made options 2026-10-14 (the sim racing-line rungs): defaults are the
    # literals, so nothing flown changes; a racing line needs all three above them
    "course_thrust_max": ("thrust_max", None),
    "course_ff_acc_max": ("ff_acc_max", None),
    "course_curv_preview_m": ("curv_preview_m", None),
    "course_tilt_vector": ("tilt_vector", None),
    # --course-law timed_line's and ohio's numbers (2026-10-14; geo_tracker.TimedLineTracker, OhioTracker): each
    # default is "off", pq1 never reads them and ohio reads each only with its term on (--course-ohio-terms)
    "course_ff_lead_s": ("ff_lead_s", None),
    "course_ff_lead_thr_s": ("ff_lead_thr_s", None),
    "course_att_lead_s": ("att_lead_s", None),
    "course_drag_dx": ("drag_dx", None),
    "course_drag_dy": ("drag_dy", None),
    "course_drag_kq": ("drag_kq", None),
    "course_drag_dz": ("drag_dz", None),
    "course_yaw_flat": ("yaw_flat", None),
}

# dest -> (lowest, highest) accepted with --law course. The edges that come from a measurement:
# course_ex_max under 0.75 froze the integral on a thrust-map error (the sim's climb-away at
# 0.5); kx above 4 is past the box's own pilot takeover (Frodo 0173, kp 8: 96 % overshoot) by a
# margin the course's slower, clamped loop does not have. The rest keep a typo off the pad.
# The hover law's position gain and the course law's, pair by pair: a course run must state
# both and they must be equal (check_args).
COURSE_GAIN_PAIRS = (("pos_kp", "course_kx_xy"), ("pos_kd", "course_kv_xy"), ("pos_ki", "course_ki_xy"))
# The farthest gate the estimator may take a RANGED fix from, whatever LOC_MAX_RANGE_M asks for.
LOC_MAX_RANGE_CEILING_M = 18.0
COURSE_GAIN_BOUNDS = {
    "course_kx_xy": (0.5, 4.0), "course_kv_xy": (1.0, 6.0),
    "course_kx_z": (0.5, 4.0), "course_kv_z": (1.0, 6.0),
    "course_ki_xy": (0.0, 1.0), "course_ki_z": (0.0, 1.0),
    "course_int_max_xy": (0.0, 1.5), "course_int_max_z": (0.0, 3.0),
    "course_ex_max": (0.75, 2.0),
    "course_catchup_v": (0.0, 3.0),
    "course_tilt_max_deg": (5.0, 20.0), "course_att_slew_dps": (10.0, 60.0),
    "course_a_lat_max": (0.5, 4.0), "course_a_stop": (0.3, 3.0),
    "course_speed_rate": (0.1, 2.0), "course_max_lead": (0.1, 1.5),
    "course_k_att": (1.0, 8.0), "course_k_damp": (0.0, 0.5),
    # the three literals' bounds stop at the literal: on the pad these can be lowered, not raised
    "course_thrust_max": (0.8 * 9.80665, 1.8 * 9.80665), "course_ff_acc_max": (0.0, 10.0),
    "course_curv_preview_m": (1.0, 4.0),
    "course_tilt_vector": (0.0, 0.0),    # unflown: the per-axis decompose only, on the pad
    # --course-law timed_line and ohio are unflown: their numbers at "off" on the pad (the laws are refused there)
    "course_ff_lead_s": (0.0, 0.0), "course_ff_lead_thr_s": (0.0, 0.0), "course_att_lead_s": (0.0, 0.0),
    "course_drag_dx": (0.0, 0.0), "course_drag_dy": (0.0, 0.0), "course_drag_kq": (0.0, 0.0),
    "course_drag_dz": (0.0, 0.0), "course_yaw_flat": (0.0, 0.0),
    "course_yaw_accel_dps2": (0.0, 0.0), "course_ohio_motor_exp": (0.0, 0.0),
}


def load_speed_table(path):
    """--course-speed-table's file -> {"s": [...], "v": [...]} (s on the race path, from its start). A
    relative path is the repository's."""
    import json as _json
    import os as _os
    full = path if _os.path.isabs(path) else _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(
        _os.path.abspath(__file__)))), path)
    d = _json.load(open(full))
    return {"s": [float(x) for x in d["s_race"]], "v": [float(x) for x in d["v"]]}


def course_gain_kwargs(a):
    """The GeoGains keyword arguments the --course-* gain options stand for, arrays assembled
    (kx, kv, ki, a_int_max are [north, east, down])."""
    arrays, out = {}, {}
    for dest, (field, idx) in COURSE_GAIN_DESTS.items():
        v = float(getattr(a, dest))
        if idx is None:
            out[field] = v
        else:
            arr = arrays.setdefault(field, np.full(3, np.nan))
            arr[list(idx)] = v
    for field, arr in arrays.items():
        if np.any(np.isnan(arr)):
            raise ValueError(f"COURSE_GAIN_DESTS leaves GeoGains.{field} partly unset: {arr}")
        out[field] = arr
    return out


def _layer_rank(a, src):
    """Where a setting came from, as the layer order parse_args resolves in: 0 the argparse
    default, 1 autonomy.yaml, 2 the profile, 3 the attempt, 4 the command line."""
    if src == "cli":
        return 4
    if src == getattr(a, "run_config_used", None):
        return 3
    if src == getattr(a, "profile_used", None):
        return 2
    if src.startswith("yaml:"):
        return 1
    return 0


def course_a_h_max(a):
    """m/s^2; the horizontal acceleration the course's tilt limit can deliver, g tan(tilt)."""
    return 9.80665 * math.tan(math.radians(a.course_tilt_max_deg))


def parse_poll_hz(text):
    out = {}
    for item in filter(None, (t.strip() for t in text.split(","))):
        name, _, hz = item.partition("=")
        if name not in Poller.CMDS or not hz:
            raise argparse.ArgumentTypeError(f"--poll-hz: want name=hz with name in {sorted(Poller.CMDS)}, got {item!r}")
        out[name] = float(hz)
    return out


def parse_span(text):
    """'A:B' seconds -> (A, B), 0 <= A < B; for --fake-vision-drop."""
    a, sep, b = text.partition(":")
    try:
        lo, hi = float(a), float(b)
    except ValueError:
        lo = hi = None
    if not sep or lo is None or lo < 0 or hi <= lo:
        raise argparse.ArgumentTypeError(f"want A:B seconds with 0 <= A < B, got {text!r}")
    return (lo, hi)


def _ohio_checks(ap, a):
    """--course-law and --course-ohio-terms after every layer: the alias written as the law it names, timed_line
    and ohio refused off the simulator, terms with any other law refused, each term on with its numbers (and the
    terms it needs, none it excludes), and the throttle_curve term's exponent handed to the guidance's map
    (--course-thrust-exp)."""
    from aigp.registry import COURSE_LAW_ALIASES, COURSE_LAW_NAMES, NATIVE_COURSE_LAW_NAMES, ohio_terms
    a.course_law = COURSE_LAW_ALIASES.get(a.course_law, a.course_law)     # geometric -> pq1
    known = COURSE_LAW_NAMES + NATIVE_COURSE_LAW_NAMES
    if a.course_law not in known:
        ap.error(f"--course-law {a.course_law}: unknown; known: {', '.join(known)}")
    try:
        a.course_ohio_terms = ",".join(ohio_terms(a.course_ohio_terms))
    except ValueError as e:
        ap.error(f"--course-ohio-terms: {e}")
    terms = a.course_ohio_terms.split(",") if a.course_ohio_terms else []
    if a.course_law not in ("pq1", "se3") and not getattr(a, "sim_lift_bounds", False):   # se3: its own --fake check
        ap.error(f"--course-law {a.course_law} is unflown: a simulator (--sim-lift-bounds) only")
    if terms and a.course_law != "ohio":
        ap.error(f"--course-ohio-terms {a.course_ohio_terms} is --course-law ohio's; the law here is {a.course_law}")
    if a.course_law != "ohio":
        return
    if a.course_tilt_vector:
        ap.error("--course-tilt-vector is pq1's: ohio's thrust vector is its term thrust_vector")
    if a.course_yaw_flat:
        ap.error("--course-yaw-flat is timed_line's: ohio's are its terms body_yaw_rate and no_yaw_damping")
    need = {"rotor_drag": ("course_drag_dx", "course_drag_dy", "course_drag_kq"), "dead_time_lead": ("course_ff_lead_s", "course_ff_lead_thr_s"),
            "angle_lag_lead": ("course_att_lead_s",), "throttle_curve": ("course_ohio_motor_exp",),
            "command_drag": ("course_drag_kq", "course_drag_dz")}
    for t, dests in need.items():
        vals = [float(getattr(a, d)) for d in dests]
        if any(not (v >= 0.0 and math.isfinite(v)) for v in vals):
            ap.error(f"--course-law ohio: {', '.join('--' + d.replace('_', '-') for d in dests)} must be finite and >= 0")
        if t in terms and not any(v > 0.0 for v in vals):
            ap.error(f"--course-ohio-terms {t}: set {' or '.join('--' + d.replace('_', '-') for d in dests)} (from the "
                     "fitted plant: runs/archive/ohio_full.yaml); none is assumed")
    if "throttle_curve" in terms and float(a.course_thrust_exp) != 1.0:
        ap.error(f"--course-ohio-terms throttle_curve maps thrust to the stick through the FC's own throttle path "
                 f"(aigp.control.fc_throttle, from the dump); --course-thrust-exp {a.course_thrust_exp:g} "
                 f"({a.config_provenance.get('course_thrust_exp', '?')}) is a second map and must be left at 1")


def _course_law_names():
    """Every --course-law spelling, aigp.registry.course_law_choices(): the laws, then the aliases (one list;
    tools/sim_racing/test_ohio_law.py holds it to the classes geo_tracker registers). Without flight_client
    importable, the flown law only."""
    try:
        from aigp.registry import course_law_choices
        return course_law_choices()
    except Exception:
        return ("pq1", "geometric")


def _yaw_names():
    """The legal --course-yaw names, from the registry rather than a literal.

    A hardcoded list here and another in the launcher's loader is exactly how
    runs 0120-0135 flew the wrong yaw law: the board accepted `plan` while the
    loader refused it, so the yaml could not ask for the law that had just been
    merged, and nothing warned anyone. Both read aigp.registry.YAW_NAMES now.

    Falls back to the literal only if flight_client is not importable, so
    --help still works on a broken checkout.
    """
    try:
        from aigp.registry import YAW_NAMES
        return YAW_NAMES
    except Exception:
        return ("handoff", "next_gate", "plan", "plan_localize", "plan_occl", "plan_stack", "plan_stack_back9t",
                "plan_stack_back_all", "tangent")


def _sim_profile_names():
    """The profiles that fly only in a simulator (aigp.registry.SIM_PROFILE_NAMES), refused
    without --fake. The fallback keeps the refusal on a checkout whose flight_client does not
    import: it fails safe."""
    try:
        from aigp.registry import SIM_PROFILE_NAMES
        return SIM_PROFILE_NAMES
    except Exception:
        return ("gazebo",)


def _control_names():
    """The legal --control presets, from the registry for the same reason: the
    list was spelled out here AND in gate_hover.sh's loader."""
    try:
        from aigp.registry import CONTROL_NAMES
        return CONTROL_NAMES
    except Exception:
        return ("p", "pd", "pid")


def build_parser(doc=None):
    doc = __doc__ if doc is None else doc
    ap = argparse.ArgumentParser(description=doc.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=doc)
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="settings file ('' for none)")
    ap.add_argument("--drone", default=None, help="the drone: the section of the settings file and whose calibration loads (default: the AIGP_DRONE parameter, else ~/.drone_name; neither is an error)")
    ap.add_argument("--profile", default=None, metavar="NAME",
                    help="layer 2: the kind of run, runs/<NAME>.yaml on THIS machine "
                         "(~/runs on the board, <repo>/runs on the laptop). Keys are this "
                         "file's long options with '_' for '-', one to one; `env:` is the "
                         "only other key. Over autonomy.yaml, under --run-config and under "
                         "the command line")
    ap.add_argument("--run-config", default=None, metavar="PATH",
                    help="layer 3: ONE attempt, runs/attempts/<YYYY-MM-DD>_<am|pm>/<name>.yaml. "
                         "May override anything the profile sets, safety bounds included. "
                         "The board has no RTC: the caller resolves the session and passes "
                         "the path")
    ap.add_argument("--run-file", default=None, metavar="PATH",
                    help="layer 3b (2026-11-20): the ONE run file of a planned run (runs/planned/<name>.yaml; seqlib/run_file.py): the same "
                         "keys as a profile, over --profile and --run-config, under the command line. Its `launch:`, `node_params:` and "
                         "`ros:` sections are the ROS launch's; the launch records the file's content in the run")
    ap.add_argument("--print-config", action="store_true",
                    help="resolve the four layers, print the result as JSON on stdout and exit "
                         "0. Nothing is opened: no serial port, no camera, no run directory. "
                         "A caller and the flight then read ONE resolution (the launcher ./run, "
                         "removed 2026-12-08, used it for the mask it checked against the FC dump "
                         "and the yaw law it md5-checked the plan for)")
    ap.add_argument("--port", default=DEFAULT_PORT,
                    help="the FC's serial port (default: /dev/betaflight when it exists, else /dev/ttyTHS1; the run records which and why)")
    ap.add_argument("--baud", type=int, default=460800)
    ap.add_argument("--service", action="store_true",
                    help="run flight after flight until SIGTERM (the boot service); default is one flight")
    ap.add_argument("--max-flights", type=int, default=0, help="--service: stop after N flights (0 = no limit)")
    ap.add_argument("--max-session-s", type=float, default=1500.0, help="stop this long after PROCESS start, pad time included (0 = no limit); 1500 = what Gollum 0185 flew (2026-09-22), the default since 2026-09-24")
    ap.add_argument("--console", choices=["problems", "all"], default="problems",
                    help="what the console echoes of the checks: problems (default since 2026-09-22) prints a "
                         "check or an arm verdict only when it FAILs or WARNs -- a course run used to echo 22 "
                         "PASS lines at PREFLIGHT and 22 more at the arm, and the one FAIL sat among them; every "
                         "line still goes to events.txt and the event topic. all = the old console")
    ap.add_argument("--fake", action="store_true", help="in-process fake FC and pilot; no hardware")
    ap.add_argument("--fake-pilot", default="normal", choices=sorted(FakePilot.SCENARIOS),
                    help="--fake: the scripted pilot")
    ap.add_argument("--fake-course-raise-s", type=float, default=0.0,
                    help="--fake: the course law raises RuntimeError this many seconds into COURSE, to "
                         "exercise the exception net (0 = never)")
    ap.add_argument("--sim-lift-bounds", action="store_true",
                    help="--fake only, a SIMULATOR's racing run (2026-10-14, runs/gazebo_racing_line_50deg.yaml): "
                         "skip COURSE_GAIN_BOUNDS, the --law course bounds that keep a typo off the pad (tilt "
                         "<= 20 deg, slew <= 60 deg/s, a_lat <= 4, ...). Refused without --fake")
    ap.add_argument("--sim-plant", choices=("nominal", "legacy"), default="nominal",
                    help="--fake only, the SIMULATOR's plant (tools/ros2/bundle.py, tools/ros2/plant/gollum.yaml): the "
                         "`nominal` set (2026-10-14 evening: the fit where Gollum's PQ1 flights measured a value, the "
                         "literature or the FC's own physics where not; the default) or the `legacy` set every run flew "
                         "before it. Neither changes a flight setting of the stack")
    ap.add_argument("--sim-realism", default="",
                    help="--fake only, the SIMULATOR's plant (tools/ros2/plant/gollum.yaml `realism`, native/sim/quad_plant.hpp "
                         "Realism): the extra physical effects to switch on, comma-separated (rotor_drag, inflow, "
                         "ground_effect, spool, rotor_inertia, rc_smoothing, fc_filters, iterm_relax, throttle_boost), "
                         "`all` or `none`. Default none: the plant as it was, bit for bit. Changes no flight setting")
    ap.add_argument("--sim-drag", choices=("high", "low"), default=None,
                    help="--fake only, the SIMULATOR's plant: replace the set's horizontal drag with the high end "
                         "(the V5 model's quadratic, 7.1 m/s^2 at 12 m/s, the legacy set's) or the low end (the "
                         "linear 0.24 /s Gollum's PQ1 flights measure at <= 2.5 m/s, 2.9 m/s^2 at 12): "
                         "tools/ros2/plant/gollum.yaml `drag`. Unset: the set's own (nominal: 0.243 /s and "
                         "0.012 /m, 4.6 m/s^2 at 12). Racing speed is an extrapolation either way")
    ap.add_argument("--fake-vision-drop", type=parse_span, default=None, metavar="A:B",
                    help="--fake --gate-source fake --gate-map: no sightings from A to B seconds after COURSE "
                         "begins (the map source's outage), to exercise --course-lost")
    ap.add_argument("--override-mask", type=int, default=MASK_WANTED,
                    help="expected msp_override_channels_mask: 8 = throttle only (the pilot flies roll, pitch, "
                         "yaw), 15 = all four sticks")
    ap.add_argument("--fake-mask", type=int, default=None, help="--fake: the FC's override mask (default --override-mask)")
    ap.add_argument("--fake-camera-real", action="store_true",
                    help="--fake: open the BOARD'S REAL camera and detector against the fake FC and "
                         "scripted pilot, so detector cost can be measured with no transmitter and no "
                         "arming (`deprecated/docs/DETECTOR_COST_FRODO.md`). The IMU is then the toy plant's, so the pose "
                         "and every association are synthetic: det_ms and obs/frame are real, the "
                         "identity results are not")
    ap.add_argument("--fake-tilt-s", type=float, default=0.0, help="--fake: attitude tilted for the first N s")
    ap.add_argument("--fake-hover-throttle", type=float, default=0.38, help="--fake: the toy plant's true hover throttle")
    ap.add_argument("--sim-rtf", type=float, default=1.0,
                    help="the ROS 2 simulator's pace, x real time: Gazebo's real_time_factor, and with gazebo.launch.py "
                         "lockstep:=true the most the lockstep plant's clock may run (1: real time)")
    ap.add_argument("--fake-angle", choices=["always", "override"], default="always",
                    help="--fake: ANGLE on its own switch, or on the override switch")
    ap.add_argument("--dry-run", action="store_true",
                    help="throttle never above idle; phases after engage run on timers")
    ap.add_argument("--bench", action="store_true",
                    help="props off, NO pilot: engage right after the verdict with the FC disarmed (ARM is never "
                         "sent, the throttle stays at idle, --dry-run and --no-override-check implied), run the "
                         "phases on their timers and log the whole chain -- camera, PnP (gate/anchor), the hover "
                         "law (hover/gatehold) and the sticks (cmd) -- as ~/flightlogs/NNNN_bench/. Carry the "
                         "drone by hand to see the commands answer. Ctrl-C or --max-session-s ends it")
    ap.add_argument("--watch", type=float, default=0.0, metavar="S",
                    help="no pilot, no arm, no flight law: after the verdict run the whole stack S seconds -- "
                         "camera, detector, the anchor or (--gate-map) the map fusion, the ESKF at the poll rates, "
                         "the idle RC frame -- logged as ~/flightlogs/NNNN_watch/, then end. --bench implied (the "
                         "FC stays disarmed, ARM is never sent, throttle idle, no transmitter needed). Needs a "
                         "--gate-source. GATE_WATCH_TEST.md; read it with onboard/gate_watch_report.py")
    ap.add_argument("--walk", type=float, default=0.0, metavar="S",
                    help="carry the drone through the course by hand to map it (docs/runbooks/walk-the-course.md): at most S "
                         "seconds, no flight, no map, no pilot, logged as ~/flightlogs/NNNN_walk/. Read-only towards the FC: no "
                         "RC stream is started and nothing is ever sent but MSP requests, so the FC cannot be armed or commanded "
                         "by this process. Every frame's sightings go to the `walk_sight` topic with their corner pixels, and "
                         "this drone's calibration to `walk_camera`, for tools/slam/gate_slam.py --walk. Refused without the "
                         "drone's own camera_intrinsics.json. Ends at S, or on SIGINT")
    ap.add_argument("--runs-dir", default=None,
                    help="default ~/flightlogs (--fake: <repo>/fake_runs -- it was <repo>/runs "
                         "until 2026-09-20, which is now the run CONFIGS and is tracked)")
    ap.add_argument("--preroll-s", type=float, default=10.0)
    ap.add_argument("--stop-delay-s", type=float, default=1.5, help="run closed this long after the disarm")
    ap.add_argument("--min-free-gb", type=float, default=2.0)
    ap.add_argument("--camera", choices=["on", "off", "test"], default="on",
                    help="record the camera (test: videotestsrc, no hardware)")
    ap.add_argument("--mask-check", choices=["dump", "cli", "skip"], default="dump",
                    help="dump: the saved fc_config/<drone>/*/dump_all.txt named by --fc-dump (a run yaml's fc_dump:), "
                         "or the drone's only one; several and none named is an error; cli: read the live FC "
                         "(reboots it; on Bilbo that needs a power cycle after)")
    ap.add_argument("--fc-dump", default=None,
                    help="the FC dump PREFLIGHT, the throttle path and the sim plant read: a dump_all.txt, its folder, or a folder name under "
                         "fc_config/<drone>/. Precedence: this flag > the run config's fc_dump: > the profile's > the "
                         "drone's only dump; two or more and none named is an error listing them")
    ap.add_argument("--loop-hz", type=float, default=50.0)
    ap.add_argument("--rc-hz", type=float, default=100.0, help="RC frames per second (each costs an FC tick)")
    ap.add_argument("--poll-hz", type=parse_poll_hz, default="imu=200,attitude=50,altitude=2,rc=5,battery=1",   # what Gollum 0185 flew (2026-09-22), the default since 2026-09-24

                    help="FC poll rates, name=hz comma-separated (imu, attitude, altitude, status, rc, battery; "
                         "0 = off, except imu=0 = every free request), e.g. imu=200,attitude=50,altitude=2,rc=5,"
                         "battery=1. Default imu 200, attitude 50, altitude 10, status 5, rc 10, battery 2. The "
                         "sequential poller makes ~900 requests/s at 460800 baud with the FC's serial task at "
                         "2000 Hz (~100/s at the old 100 Hz); the RC stream takes --rc-hz more")
    ap.add_argument("--cmd-timeout-s", type=float, default=2.0,
                    help="RCTransmitter's own stale timeout; the stall guard acts first")

    g = ap.add_argument_group("airframe")
    g.add_argument("--imu-axes", default="x,-y,-z", help="signed permutation FC board -> FRD (METHOD 3.4)")
    g.add_argument("--spawn-yaw-deg", type=float, default=0.0, help="nose along gate 1's through-axis")
    g.add_argument("--accel-scale", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="per-axis specific-force scale from the six-side calibration "
                        "(calibration/<drone>/README.md); default 1,1,1")
    g.add_argument("--sigma-wb0", type=float, default=None,
                   help="rad/s, uncertainty on the gyro bias the rest span seeds; per drone from "
                        "its Allan curve (calibration/<drone>/README.md); default 0.005")
    g.add_argument("--native-cuda", choices=["allow", "require"], default="require",   # what Gollum 0185 flew (2026-09-22), the default since 2026-09-24

                   help="require: PREFLIGHT refuses unless the v2 detector module carries the CUDA dense stage "
                        "and a device answers (`gpu_status()` naming the GPU); a CPU-only build (`cuda: not "
                        "built`), a failed init or a retired stage is a hard FAIL. allow (default): either runs, "
                        "the state is a PASS line in events.txt. Gollum's attempts pin require (owner, 2026-09-22)")
    g.add_argument("--native", choices=["off", "eskf", "detector", "both"], default="both",
                   help="the estimator and/or the gate detector in C++ (native/README.md). both is the default since "
                        "2026-09-21 pm (what every flight since 0103 and Frodo 0192 flew; off until then, for the "
                        "laptop's fake flights, which type --native off). Sets ESKF15_NATIVE "
                        "and DET_NATIVE before either is imported (the detector's worker inherits them). Same "
                        "outputs as the Python, bit for bit where the libraries match. PREFLIGHT fails "
                        "'native modules' when one asked for is not built on this board (sync-drone.sh push "
                        "builds them)")
    g.add_argument("--native-est", choices=["off", "on"], default="off",
                   help="the estimator in C++ past what flew 0185 (stage 2 of the C++ port, "
                        "docs/architecture/cpp-port-and-ros2.md): 2a, the filter's orchestration "
                        "(apply_at, rewind_scope, reanchor, the pad and level updates, the seed; "
                        "ESKF15_NATIVE_FULL); 2b, the map fusion (map_fusion_native.NativeMapFusion); "
                        "2c, the estimator wrapper (seqlib.native_est.NativeEstimator). "
                        "off (default): what flew. Needs --native eskf/both. "
                        "Held to the regression baseline (tools/replay/run.py check --native-est)")
    g.add_argument("--native-det", choices=["off", "on"], default="off",
                   help="the gate detector's per-frame orchestration in C++ (stage 4 of the C++ port, "
                        "docs/architecture/cpp-port-and-ros2.md): 4a, v2's half of observe_all (the "
                        "observations, the localize demotion, the publish gate, the cap; "
                        "native/detector_v2/publish_v2.cpp). Sets DET_FRAME_NATIVE for the detector's "
                        "worker. off (default): the Python that flew 0185. Needs --native detector/both and "
                        "a v2 --gate-detector mode. Held to the regression baseline (tools/replay/run.py "
                        "check --native-det)")
    g.add_argument("--native-log", choices=["off", "on"], default="off",
                   help="the session's records in C++ (native/logging, stage 5 of the C++ port, "
                        "docs/architecture/cpp-port-and-ros2.md): the pre-roll ring, the .aigplog sink and its "
                        "writer thread, the run directory, events.txt (seqlib.native_log.NativeFlightLog). The "
                        "file format is unchanged. off (default): the Python that flew 0185. Held to the "
                        "regression baseline (tools/replay/run.py check --native-log). Needs native/build.sh "
                        "logging; the session refuses to start without it")
    g.add_argument("--native-seq", choices=["off", "on"], default="off",
                   help="the sequencer in C++ (native/sequencer, stage 6 of the C++ port, "
                        "docs/architecture/cpp-port-and-ros2.md): the control tick (the watchdogs and every "
                        "phase's logic), the phase machine, PREFLIGHT's verdict and the flight loop "
                        "(seqlib.native_seq); start_sequence stays its host. off (default): the Python that "
                        "flew 0185. Held to the regression baseline (tools/replay/run.py check --native-seq). "
                        "Needs native/build.sh sequencer; the session refuses to start without it")
    g.add_argument("--ros-bridge", choices=["off", "on"], default="off",
                   help="publish every record this process logs as ROS 2 messages too, on the node graph's "
                        "topics (seqlib.ros_bridge, stage R2 of docs/architecture/cpp-port-and-ros2.md): Foxglove "
                        "and rosbag2 see the process as they see the C++ nodes. Publish only: nothing is "
                        "subscribed, so what flies is unchanged. Needs the ROS 2 workspace sourced (rclpy, "
                        "aigp_msgs); the session refuses to start without it. off (default)")
    g.add_argument("--native-cam", choices=["off", "on"], default="off",
                   help="the camera in C++ (native/camera and native/recording, stage 5 of the C++ port): the "
                        "GStreamer pipeline, the frame stamps, the raw tap, the encoded pre-roll ring and the "
                        "run's camera.mkv (seqlib.native_cam.NativeCameraCapture). off (default): the Python "
                        "that flew 0185 (sysid_logger.CameraCapture). Needs native/build.sh camera; the "
                        "session refuses to start without it")
    g.add_argument("--native-ctl", choices=["off", "on"], default="off",
                   help="the guidance and control laws in C++ (native/control, stage 3 of the C++ port, "
                        "docs/architecture/cpp-port-and-ros2.md): 3a, the level law "
                        "(seqlib.native_ctl.NativeFlightLaw); 3b, the course law (NativeGeometricTracker: "
                        "the tracker, its progress and yaw sources); 3c, the hover law (NativeHoverController) and the "
                        "circle and sysid references; 3d, the gate hold (NativeGateHold). off (default): the Python that flew 0185. "
                        "Held to the regression baseline (tools/replay/run.py check --native-ctl). Needs "
                        "native/build.sh control; the session refuses to start without it")
    g.add_argument("--native-fc", choices=["off", "on"], default="off",
                   help="the FC link in C++ (native/fc_link, stage 1 of the C++ port): the MSP driver, the "
                        "poller's schedule and decode, the RC stream's frame and the stall guard, which becomes "
                        "the transmitter's own check (docs/architecture/cpp-port-and-ros2.md). off (default): "
                        "the Python that flew 0185. Held to its regression baseline (tools/replay/run.py check "
                        "--native-fc). Needs native/build.sh fc_link; the session refuses to start without it")
    # the modes, their old spellings and the named presets (V3 = V1pV2 + the candidate's
    # parameters, resolved to the base mode in _derive_params), all from aigp.registry's ONE
    # declared list (detector_choices; stdlib only, so nothing heavy is imported to build the parser)
    from aigp.registry import detector_choices
    g.add_argument("--gate-detector", choices=list(detector_choices()),
                   default="V1pV2",
                   help="which gate path measures the single gate (GATE_DETECTOR_MODE for the "
                        "detector's worker). V1pV2 is the default since 2026-09-21 pm (Frodo 0192; classical until "
                        "then). classical: the classical fits alone. v2: "
                        "the corner-centric path alone (gate_corners_v2; DET_CORNERS_V2), the "
                        "sighting's reason saying where it has no trusted pose. hybrid-v2-first: "
                        "v2, then the classical fits on the same frame where v2 accepted nothing "
                        "(what --gate-detector v2 was before the four modes). hybrid-v1-first: the "
                        "classical fits, then v2 on the same frame where they accepted nothing. "
                        "V1pV2 (spelled hybrid-merge before 2026-09-20, still accepted): on a MAP "
                        "run, every classical fit plus v2 on the blobs the classical stage did not "
                        "fit -- per blob, not per frame, so v2 can add the far or clipped gate in a "
                        "frame where v1 fitted the near one and can never displace a classical fit "
                        "(docs/FLIGHTPATH_V2_SAFETY.md). It is the detector a map run should fly. On "
                        "the single gate it is hybrid-v1-first (one blob). All "
                        "but classical run v2, in C++ (native/detector_v2, DET_V2_NATIVE) with "
                        "--native detector/both. A --gate-map run takes the same four modes with "
                        "the same same-frame fall-through: that path is gate_detector.observe_all, "
                        "which since 2026-09-19 dispatches on GATE_DETECTOR_MODE exactly as "
                        "gate_hold does, so a mode means on the course what it means on the box. "
                        "One difference there: v2's output is published as detect_and_observe_v2 "
                        "returns it, rejects included, and map_fusion's own gating stands behind "
                        "it; the verdict and trusted pose only decide whether the other stage runs. "
                        "V3 (2026-10-13): V1pV2 PLUS the V3 candidate's parameters "
                        "(flight_client/detector_presets.py, docs/V3_CANDIDATE.md): the chroma segmentation, "
                        "the colour-guard fix, DET_MERGE_IOU 0.6, DET_V2_FILTER_MIN_CONFIRMED 3, the dim-ring "
                        "partial. The worker runs mode V1pV2 with those parameters; an explicit run yaml "
                        "`params:` value beats the preset's. Needs the C++ v2 (--native detector or both) "
                        "with the camera: the chroma segmentation exists only in C++. "
                        "learned (a --gate-map run with --native detector/both only): the corner net "
                        "(flight_client/gate_net.py, DET_NET_*; runs/archive/learned.yaml) through v2's "
                        "pose, verdict and publish chain, the classical V1pV2 on the frames "
                        "DET_NET_FALLBACK names; PREFLIGHT's `learned detector` check refuses an "
                        "unbuildable model")
    from aigp.registry import GATE_UPRIGHT_NAMES
    g.add_argument("--gate-upright", choices=list(GATE_UPRIGHT_NAMES), default="body",
                   help="the frame every detector path's 'the gate stands upright' normal test reads "
                        "the PnP normal in (flight_client/gate_upright.py; DET_GATE_UPRIGHT for the "
                        "detector's worker). body (default, what flew): |normal_body.z| and |normal_cv.y| "
                        "<= 0.45 -- the world's vertical only while the drone is level, so past ~27 deg "
                        "of pitch or roll every fit of an upright gate is demoted to bearing-only (the "
                        "50 deg racing line, diagnostics/2026-10-14_sim_racing_line_rungs). level: the "
                        "normal against the world's down at the frame's capture, from the attitude the "
                        "frame already carries (the FC's roll/pitch at t_cap, the pair map_fusion levels "
                        "with). Not flown")
    g.add_argument("--allow-unverified", action="store_true",
                   help="fly a v2 mode with the PUBLISH GATE OFF (DET_VERIFIED_ONLY=0): every v2 "
                        "candidate reaches map_fusion, rejects included. Refused without this flag, "
                        "because that is what the 2026-09-19 night flew without anyone choosing it "
                        "-- the board offered 10.6 sightings a frame, 75 %% of them pose-less "
                        "v2+corners+mixed fragments, and MapFusion.offer ran 24-41 %% of wall-clock "
                        "time under the estimator lock (board_vs_checkout.md 3.4, H1). A measurement "
                        "sweep is the only reason to want it, and it must be asked for out loud")
    g.add_argument("--far-gates-bearing", action="store_true",
                   help="v2 only: gates too far to measure become BEARING-ONLY sightings instead of "
                        "nothing (DET_V2_FAR_BEARING). Two halves: a candidate the C++ speed prune "
                        "keeps out of the corner extractor (size-implied range past 25 m, or past the "
                        "4-candidate area cap) comes back with its centroid as a bearing and no range, "
                        "and an extracted gate whose pose solved past the localize window "
                        "(LOC_MAX_RANGE_M, 18 m) is published with range_trusted cleared rather than "
                        "trusted out to 80 m. map_fusion fuses both with an uninformative range; the "
                        "single-gate path ignores them (it needs a trusted pose). Applies to every "
                        "--gate-detector mode but classical; off by default")
    g.add_argument("--fc-mode", choices=["angle", "acro"], default="angle")
    g.add_argument("--stick-signs", default="1,1", help="acro: per-axis roll,pitch[,yaw] stick sign")
    g.add_argument("--att-kp", type=float, default=4.0, help="acro: deg/s of rate per deg of tilt")
    g.add_argument("--max-rate-dps", type=float, default=120.0)
    g.add_argument("--hover-throttle-guess", type=float, default=0.40,
                   help="used when --hover-throttle is not set: start low, the altitude integrator finds hover")
    g.add_argument("--alt-ki-level", type=float, default=0.03, help="level law: throttle per m*s of altitude error")
    g.add_argument("--alt-i-max", type=float, default=0.05, help="level law: altitude integrator clamp, throttle")
    g.add_argument("--alt-i-band-m", type=float, default=0.30,
                   help="level law: integrate only while |altitude error| is below this")
    g.add_argument("--liftoff-m", type=float, default=0.15,
                   help="z_up at liftoff: the level law's integrator and throttle floor wait for it, and the "
                        "ESKF's at-rest updates stop at it")
    g.add_argument("--liftoff-mps", type=float, default=0.15, help="or this climb rate (ESKF latch)")
    g.add_argument("--thr-band", type=float, default=0.10,
                   help="level law: throttle limited to hover +- this (floor only once lifted)")
    g.add_argument("--ceiling-margin-m", type=float, default=0.0,
                   help="land when this far above the altitude reference; 0 = off (off since 2026-09-18: "
                        "--fence-up is the ceiling, and the hover throttle follows the battery)")
    g.add_argument("--baro-alpha", type=float, default=0.4, help="baro alpha-beta filter: position gain")
    g.add_argument("--baro-beta", type=float, default=0.05, help="baro alpha-beta filter: velocity gain")
    g.add_argument("--hover-throttle", type=float, default=None,
                   help="fraction 0..1 from the logged manual hovers; without it the verdict never passes "
                        "(manual flights are still logged)")
    g.add_argument("--hover-v-ref", type=float, default=0.0,
                   help="V; > 0: --hover-throttle is the hover measured at this LOADED battery voltage, and in "
                        "flight the hover law and the course's thrust map use it scaled to the battery "
                        "(hover_controller.hover_throttle_at: x (v_ref / V)^--hover-v-exp). 0 = the constant")
    g.add_argument("--hover-v-exp", type=float, default=1.0, help="exponent of the voltage scaling (1: duty ~ 1/V)")
    g.add_argument("--hover-v-tau-s", type=float, default=2.0, help="s; low-pass on the battery voltage it uses")
    g.add_argument("--idle-throttle", type=float, default=0.06)
    g.add_argument("--liftoff-throttle", type=float, default=None, help="default 0.9 x hover")
    g.add_argument("--max-throttle", type=float, default=0.60)
    g.add_argument("--thr-slew", type=float, default=0.5, help="throttle fraction per second")
    g.add_argument("--alt-kp", type=float, default=0.10, help="throttle per metre of altitude error")
    g.add_argument("--alt-kd", type=float, default=0.08, help="throttle per m/s of climb-rate error")
    g.add_argument("--alt-omega", type=float, default=0.0,
                   help="rad/s; > 0 derives --alt-kp/kd/ki (both laws) from this natural frequency, --alt-zeta "
                        "and the airframe's hover throttle through the thrust map, so the loop's response is the "
                        "same on every airframe (hover_controller.alt_gains_from; run 0023). 0: the plain gains")
    g.add_argument("--alt-zeta", type=float, default=0.8, help="damping ratio for --alt-omega")
    g.add_argument("--thrust-map-exp", type=float, default=1.0,
                   help="thrust ~ throttle^exp: the slope the derived gains and the fake plant use. 1 is the linear "
                        "assumption the toy scenarios were built on; autonomy.yaml sets 2, measured on Frodo "
                        "(2026-09-18, run 0023: with 2 the toy reproduces that flight from a 0.02 hover error)")
    g.add_argument("--thr-floor-frac", type=float, default=0.0,
                   help="hover law: never command less than this x hover throttle (0.7 = a descent at -5 m/s^2 "
                        "on a quadratic map, never a drop); 0 = idle only, the level law has thr_band")
    g.add_argument("--alt-source", choices=["auto", "eskf"], default="auto",
                   help="level law: auto = FC baro if reported, else ESKF; hover and course always ESKF")

    g = ap.add_argument_group("hover law (--law hover, ACRO only; hover_controller.py)")
    g.add_argument("--law", choices=["level", "hover", "course"], default="course",   # what Gollum 0185 flew (2026-09-22), the default since 2026-09-24

                   help="level: level sticks + altitude loop; hover: the position cascade (rates in ACRO, "
                        "tilt angles in ANGLE)")
    g.add_argument("--level-limit-deg", type=float, default=55.0,
                   help="Betaflight `level_limit` of the active PID profile: the tilt a full ANGLE-mode stick "
                        "commands (Bilbo profile 2: 55)")
    g.add_argument("--hold", choices=["position", "velocity", "level"], default="position",
                   help="position: full hold; velocity: damp drift only; level: attitude + yaw hold")
    g.add_argument("--att-source", choices=["fc", "eskf"], default="fc",
                   help="roll/pitch for the attitude loop; yaw and the rates are always the ESKF's (the FC's yaw is "
                        "its heading since boot, not the ESKF's frame: run 0006_bench read 166 deg on the pad)")
    g.add_argument("--control", choices=list(_control_names()), default="pid",
                   help="which terms the loops use, applied over the gains below (a preset, not a new law): "
                        "p = proportional only -- the integrators AND the velocity/rate damping terms zeroed "
                        "(--pos-kd, --pos-ki, --alt-kd, --alt-ki, --alt-ki-level, --att-kd); pd = the "
                        "integrators zeroed, the damping kept; pid = the gains as given (the default). On the "
                        "toy at 2.5 m (test_gate_hold.py, 2026-09-17): p holds 2 cm at rest but a 1 m/s gust "
                        "rings for 30 s (0.57 m worst, still 0.22 m after 20 s) and a softer --pos-kp only "
                        "widens the excursion until the gate leaves the frame; pd is 2 cm at rest and 2 cm "
                        "after the gust (the integrator winds up during an excursion: 0.11 m with it)")
    g.add_argument("--pos-kp", type=float, default=4.0, help="m/s2 per m: 4.0 = the course law's kx, what Gollum 0185 flew (2026-09-22), the default since 2026-09-24 (1.2 through Frodo 0192, 0.6 until 2026-09-21)")
    g.add_argument("--pos-kd", type=float, default=2.5, help="m/s2 per m/s: 2.5 = the course law's kv, what Gollum 0185 flew (2026-09-22), the default since 2026-09-24 (2.0 through Frodo 0192, 0.9 until 2026-09-21)")
    g.add_argument("--pos-ki", type=float, default=0.15, help="m/s2 per m*s (0.05 until 2026-09-21)")
    g.add_argument("--pos-err-max", type=float, default=1.0, help="m, position-error clamp")
    g.add_argument("--pos-int-max", type=float, default=0.5,
                   help="m/s2, clamp on the position integral (hover law); it must exceed the push it is to absorb "
                        "(Frodo 2026-09-20: 0.4-0.5 m/s2)")
    g.add_argument("--tilt-max-deg", type=float, default=8.0)
    g.add_argument("--tilt-slew-dps", type=float, default=30.0, help="attitude-reference slew")
    g.add_argument("--att-kd", type=float, default=0.15, help="rate damping on the measured body rate")
    g.add_argument("--yaw-kp", type=float, default=1.5, help="1/s")
    g.add_argument("--max-yaw-rate-dps", type=float, default=45.0)
    g.add_argument("--max-ang-accel-dps2", type=float, default=300.0, help="slew on the rate demand")
    g.add_argument("--rate-tau-s", type=float, default=0.04, help="low-pass on the rate demand")
    g.add_argument("--alt-ki", type=float, default=0.02, help="throttle per m*s")
    g.add_argument("--course-cruise", type=float, default=1.5,
                   help="m/s along the spline (--law course). 1.5 since 2026-09-21 pm, here as in runs/course.yaml: "
                        "what Frodo 0192 flew (1.8 flew every clean run through 0168 and overshoots the gate-1 stop; "
                        "1.0 was this default until 2026-09-21 am); the tracker still slows for curvature and for the stop")
    g.add_argument("--course-tilt-max-deg", type=float, default=10.0,
                   help="deg; the course's tilt limit: 10, what every course flight through 0168 and 0192 flew (15 "
                        "stood here for a day on 2026-09-21, simulated, and flew only on 0178 and 0180, which both "
                        "struck a gate). Frodo 0160 sat ON the 10 deg clamp for its last 4.5 s, 1.72 of 1.73 m/s^2, "
                        "in the bend after gate 6 at 1.95 m/s; at the 1.5 m/s cruise that bend asks ~60 %% of it. "
                        "Nothing autonomous has flown past 10 deg; the fix rate is flat down to -12 deg of pitch")
    g.add_argument("--course-att-slew-dps", type=float, default=25.0,   # 25 = what Gollum 0185 flew (2026-09-22), the default since 2026-09-24 (15 through 0192)

                   help="deg/s; the slew on the course's attitude demand: 15, the pair with the 10 deg limit that flew "
                        "every course run through 0168 and 0192 (30 stood here for a day on 2026-09-21 with the 15 "
                        "deg limit; the two go together). A fix that jumps the estimate reaches the tilt limit in "
                        "no less than tilt / this")
    g.add_argument("--course-kx-xy", type=float, default=4.0,   # 4.0 = what Gollum 0185 flew (2026-09-22), the default since 2026-09-24 (1.2 through 0192)

                   help="1/s^2; the course law's horizontal position gain: 1.2, what every course flight through 0168 "
                        "and 0192 flew (a literal in geo_tracker.GeoGains until 2026-09-21: --pos-kp never reached the "
                        "course). 2.5 with kv 3.0, the tracker-in-the-loop sim's pick (tools/course_sim.py), was the "
                        "default for a day and never flew; the box's best hover tune, 4.0, leaves the course in the sim")
    g.add_argument("--course-kv-xy", type=float, default=2.5,   # 2.5 = what Gollum 0185 flew (2026-09-22), the default since 2026-09-24 (2.0 through 0192)

                   help="1/s; the course law's horizontal velocity gain: 2.0, what flew through 0168 and 0192 (3.0 for a day, simulated)")
    g.add_argument("--course-kx-z", type=float, default=1.6, help="1/s^2; the course law's vertical position gain")
    g.add_argument("--course-kv-z", type=float, default=2.5, help="1/s; the course law's vertical velocity gain")
    g.add_argument("--course-ex-max", type=float, default=1.0,
                   help="m; clamp on the course's position error (3-D norm). The integral is FROZEN while the error "
                        "is past it, so a small value locks a standing error in: at 0.5 a +15 %% thrust-map error "
                        "climbs away and never recovers in the sim (tools/course_sim.py), at 1.0 it holds")
    g.add_argument("--course-int-max-xy", type=float, default=0.6,
                   help="m/s^2; clamp on the course law's horizontal integral")
    g.add_argument("--course-int-max-z", type=float, default=1.5,
                   help="m/s^2; clamp on the course law's vertical integral (15 %% thrust)")
    g.add_argument("--course-a-lat-max", type=float, default=0.8,   # 0.8 = what Gollum 0185 flew (2026-09-22), the default since 2026-09-24 (2.0 through 0192)

                   help="m/s^2; the speed governor's lateral-acceleration budget in a bend: v <= sqrt(this / "
                        "curvature). It should sit well under g tan(tilt limit), 2.63 at 15 deg (1.73 at 10, where "
                        "this 2.0 asked for more than the clamp could give); a run that breaks that says so at PREFLIGHT")
    g.add_argument("--course-a-stop", type=float, default=1.0,
                   help="m/s^2; the governor's deceleration into the end of the path")
    g.add_argument("--course-speed-rate", type=float, default=0.5,
                   help="m/s^2; rate limit on the commanded speed (gentle from rest)")
    g.add_argument("--course-catchup-v", type=float, default=0.0,
                   help="m/s; 0 = off (the flown law, bit for bit). Above 0 the course law's position term asks for at most kv x this "
                        "per axis, so a drone far from its reference closes at most this much faster than the reference moves. Without "
                        "it a standing position error at its clamp (--course-ex-max) holds a speed excess of kx x ex_max / kv "
                        "(1.6 m/s at kx 4, kv 2.5): the sim's 2.9 m/s into gate 9b behind a 1.5 m/s reference (README section 10.5)")
    g.add_argument("--course-max-lead", type=float, default=0.5,
                   help="m; how far the reference may lead the drone along the track (kx x this is the standing pull)")
    g.add_argument("--course-k-att", type=float, default=4.0,
                   help="1/s; the course law's attitude gain (attitude error -> body-rate demand)")
    g.add_argument("--course-k-damp", type=float, default=0.15,
                   help="the course law's damping on the measured body rate")
    g.add_argument("--course-ev-max", type=float, default=0.5,
                   help="m/s; clamp on the course's velocity error: a jumped velocity estimate asks for at most kv x this")
    g.add_argument("--course-az-max", type=float, default=1.5,
                   help="m/s^2; clamp on the course's vertical acceleration demand (+-15 %% thrust)")
    g.add_argument("--course-thrust-exp", type=float, default=1.0,
                   help="the course law's thrust map: throttle = hover x (thrust / g)^(1 / this). 1 (default) is "
                        "the one-number LINEAR map every flight has flown (hover_controller.thrust_to_throttle); 2 is "
                        "the airframe's own, thrust ~ throttle^2 (--thrust-map-exp, Frodo 0023; the simulator's "
                        "quadcopter). Equal at the hover; at a 50 deg bank's 1.56 g the linear map gives 2.42 g "
                        "(2026-10-14, the sim racing line struck gate 2's top bar on it)")
    g.add_argument("--course-thrust-max", type=float, default=1.8 * 9.80665,
                   help="m/s^2; the course law's ceiling on specific thrust (17.65 = 1.8 g, GeoGains' literal until "
                        "2026-10-14; bounded at it on the pad). The 50 deg racing line asks 21.6 (2.2 g)")
    g.add_argument("--course-ff-acc-max", type=float, default=10.0,
                   help="m/s^2; clamp on the path's feed-forward acceleration (GeoGains' literal until 2026-10-14; "
                        "bounded at it on the pad). The 50 deg racing line asks 14.6")
    g.add_argument("--course-speed-table", default=None, metavar="JSON",
                   help="a timed line's speed along the path (tools/sim_racing/line_speed_table.py: {\"s_race\": [...], "
                        "\"v\": [...]}, s from the race path's start): the governor flies v(s) in place of --course-cruise and "
                        "the curvature cap; --course-a-stop still brakes into the stop and --course-speed-rate still "
                        "slews. Unflown: --sim-lift-bounds only (2026-10-14)")
    g.add_argument("--course-tilt-vector", type=int, choices=(0, 1), default=0,
                   help="the course law's attitude from its acceleration demand: 0 (default, every flight) reads each "
                        "horizontal axis against g, atan(a / g), and clamps the horizontal at g tan(tilt); 1 points the "
                        "thrust along the whole demand, the vertical included, and clamps the horizontal at "
                        "(g - a_z) tan(tilt) (kernels.tilt_from_accel_vector). Equal in level flight at small angles; "
                        "at the 50 deg racing line's climbs the per-axis law over-delivers the horizontal 1.9 times "
                        "(2026-10-14). Unflown: --sim-lift-bounds only")
    g.add_argument("--course-law", choices=list(_course_law_names()), default="pq1",
                   help="which law flies COURSE (aigp.registry.COURSE_LAW_NAMES): pq1 (default; geometric is its old "
                        "name, an alias) is the law Gollum flew for 0185 (geo_tracker.GeometricTracker, PQ1 918bc24 bit "
                        "for bit); timed_line (2026-10-14, the sim racing line; unflown, --sim-lift-bounds only) takes "
                        "the feed-forward ahead by the loop's dead time (--course-ff-lead-s), inverts ANGLE's lag on the "
                        "line's attitude (--course-att-lead-s), feeds the airframe's drag forward (--course-drag-kq/-dz) "
                        "and turns the heading through the attitude (--course-yaw-flat, --course-yaw-accel-dps2); ohio "
                        "(2026-10-14; unflown, --sim-lift-bounds only) is pq1 with the terms named in --course-ohio-terms "
                        "switched on, a superset of timed_line; se3 is the timed min-snap reference (--course-se3-table, "
                        "made by native/control/traj/gen_traj) tracked by the geometric controller, NOT flown: the "
                        "simulator only (--fake)")
    g.add_argument("--course-ohio-terms", default="",
                   help="ohio's terms, a comma list of aigp.registry.OHIO_TERM_NAMES (thrust_vector, rotor_drag, "
                        "throttle_curve, dead_time_lead, angle_lag_lead, body_yaw_rate, command_drag, vector_collective, "
                        "no_yaw_damping, yaw_reference_first, clamp_feedback_only) and the sets `full` (the first six) and `timed_line` (what "
                        "with timed_line's numbers is --course-law timed_line bit for bit), or `none` (default, which is "
                        "pq1 bit for bit). A term on needs its numbers, from the fitted plant (runs/candidates/"
                        "ohio_full.yaml); a term off ignores them")
    g.add_argument("--course-ff-lead-s", type=float, default=0.0,
                   help="s; ohio dead_time_lead: the horizontal feed-forward this far ahead on the path, the loop's dead "
                        "time. Read only with the term on")
    g.add_argument("--course-ff-lead-thr-s", type=float, default=0.0,
                   help="s; ohio dead_time_lead: the vertical feed-forward's lead (the dead time and the motors' lag)")
    g.add_argument("--course-att-lead-s", type=float, default=0.0,
                   help="s; ohio angle_lag_lead: Betaflight ANGLE's lag, 1 / (angle_level_strength / 10), inverted on the "
                        "reference's own attitude")
    g.add_argument("--course-drag-dx", type=float, default=0.0,
                   help="1/s; ohio rotor_drag: D's body-x entry, the drag -dx v_bx fed forward from the reference velocity "
                        "and attitude (Faessler, Franchi and Scaramuzza 2018)")
    g.add_argument("--course-drag-dy", type=float, default=0.0,
                   help="1/s; ohio rotor_drag: D's body-y entry, -dy v_by")
    g.add_argument("--course-drag-kq", type=float, default=0.0,
                   help="1/m; the airframe's quadratic drag in the body's plane, -kq |v_bh| v_bh, fed forward: ohio "
                        "rotor_drag's (with -dx/-dy) or command_drag's and timed_line's (with --course-drag-dz; the "
                        "stack's V5 model and the legacy plant: 0.0493)")
    g.add_argument("--course-drag-dz", type=float, default=0.0,
                   help="1/s; timed_line's and ohio command_drag's drag along body z, -dz v_bz (0.495). 0 = none")
    g.add_argument("--course-yaw-flat", type=int, choices=(0, 1), default=0,
                   help="timed_line: 1 turns the heading demand into the BODY-z rate that gives it at the attitude flown "
                        "(r = (psi_dot cos pitch - q sin roll) / cos roll); 0 sends the Euler rate as the body rate, as "
                        "flown (ohio: its terms body_yaw_rate and no_yaw_damping)")
    g.add_argument("--course-ohio-motor-exp", type=float, default=0.0,
                   help="ohio throttle_curve: the motor's thrust ~ (its output fraction)^this, after the FC's throttle "
                        "path (curve, thrust_linear, motor range) read from the FC dump (--fc-dump, else the drone's only "
                        "fc_config/<drone>/*/dump_all.txt; two or more and none named is an error, never the newest); the stick is that path inverted at the voltage-scaled hover "
                        "throttle (aigp.control.fc_throttle)")
    g.add_argument("--course-yaw-accel-dps2", type=float, default=0.0,
                   help="deg/s^2; timed_line --course-yaw-flat 1 and ohio body_yaw_rate: the slew on the body-z demand "
                        "(the airframe's yaw torque is the limit). 0 = the shared 300, as flown")
    g.add_argument("--course-curv-preview-m", type=float, default=4.0,
                   help="m; how far ahead the speed governor reads the path's curvature (GeoGains' literal until "
                        "2026-10-14; bounded at it on the pad)")
    g.add_argument("--course-ki-xy", type=float, default=0.15,
                   help="m/s^2 per m*s; the course law's horizontal integral term, clamped at --course-int-max-xy and "
                        "seeded from the hover law's pos_int at the handover. 0 = the PD law every flight through 0145 "
                        "flew and this option's default until 2026-09-21; 0.15 is what 0160-0168 flew, from the "
                        "command line. It was sized for kx 1.2 (the hover law's integral time of 8/omega, "
                        "geo_tracker.GeoGains); the same rule at kx 2.5 gives 0.49, which is neither simulated nor flown")
    g.add_argument("--course-ki-z", type=float, default=0.25,
                   help="m/s^2 per m*s; the vertical integral term, clamped at --course-int-max-z (15 %% thrust), seeded from "
                        "the hover law's alt_int. 0 = off (the default until 2026-09-21); 0.25 is kx_z 1.6 with the "
                        "integral time of 8/omega, flown 0160-0168. A "
                        "hover_throttle 7 %% low left the PD law 0.28-0.44 m under its reference on 0143-0145")
    from aigp.registry import PROGRESS_RULE_NAMES
    g.add_argument("--course-progress", choices=list(PROGRESS_RULE_NAMES), default="sequential",
                   help="the crossing counter's rule (flight_client/course_progress.py PROGRESS_RULES). "
                        "sequential (default, what flew): crossing k alone, so one gate passed without a ranged "
                        "fix of it inside 7 m freezes the count for the rest of the flight (the 50 deg racing "
                        "line: 3 of 23 counted). resync: the first corroborated crossing whose station progress "
                        "has passed is counted and the ones before it are settled as passed unseen; `crossing` "
                        "stays the cursor (counted + settled). Not flown")
    g.add_argument("--course-progress-pass-time-s", type=float, default=0.0,
                   help="resync only: > 0 widens the corroborating range from 7 m to the along-track speed times "
                        "this (at 12 m/s, 1 s = 12 m: an uptilted camera loses a gate 8-11 m out). 0 = 7 m")
    g.add_argument("--course-yaw", choices=list(_yaw_names()), default="handoff",
                   help="the course's yaw (default handoff since 2026-09-21, here and in runs/course.yaml; it was "
                        "tangent here while the yaml decided). tangent = the path tangent ahead; next_gate = the next "
                        "opening; handoff = the gate ahead until "
                        "its PnP has been lost --course-yaw-handoff-s, then the gate after it at --course-yaw-dps "
                        "(the map fusion's accepted fixes feed it; --gate-map); or plan = the precomputed yaw "
                        "trajectory, which points wherever keeps the most of the map in frame (METHOD 6.7)")
    g.add_argument("--course-se3-table", default=None,
                   help="--course-law se3: the reference table gen_traj wrote (t, s, p, v, a, j, snap, psi and its rates)")
    g.add_argument("--course-se3-heading", choices=["table", "face_gate"], default="table",
                   help="--course-law se3: the heading the table flies (onboard/seqlib/tilt_tables.py, 2026-12-06). table (default): "
                        "the table's own (the course's tables since 2026-11-22: yaw_se3.py --objective find, planned for what the "
                        "detector can find, the camera well off the direction of travel on approach); face_gate: the table's "
                        "FACE-GATE TWIN from its manifest (same positions and timing, the heading facing the gate being flown "
                        "through, as the course law that flew 0185; make_tilt_tables.py --heading face_gate makes it), checked by "
                        "sha256 like every table. Refused when the table has no twin")
    g.add_argument("--course-se3-predict-s", type=float, default=0.03,
                   help="s; --course-law se3: the command's delay, compensated: the measured state is carried forward "
                        "this far through the model on the commands sent since, and tracked against the reference that "
                        "far ahead (0 = off). 0.03 is the SITL's measured rate-command delay (28-31 ms, timing.md); the "
                        "drone's is unmeasured. It does not lower the tracking error; it is what lets the gains below "
                        "stand: without it kR 14 oscillated and ended the flight, with it kR 16 flew (2026-11-11)")
    g.add_argument("--course-se3-kp", type=float, nargs=3, default=[10.0, 10.0, 12.0], metavar=("N", "E", "D"),
                   help="1/s^2; --course-law se3: the position error's gain, per NED axis. Tuned on the full simulator "
                        "2026-11-11 with -kv and -kr (diagnostics/2026-11-11_se3_tracking_error): 4/4/6, 3/3/4, kR 6 "
                        "(the first estimates) left 0.16-0.17 m rms between the estimate and the reference, 8/8/10, "
                        "5/5/6, 10 left 0.12, these 0.10-0.11; 12/12/14, 7/7/8, 14 and up no less, and oscillate "
                        "without --course-se3-predict-s")
    g.add_argument("--course-se3-kv", type=float, nargs=3, default=[6.0, 6.0, 7.0], metavar=("N", "E", "D"),
                   help="1/s; --course-law se3: the velocity error's gain, per NED axis")
    g.add_argument("--course-se3-ki", type=float, nargs=3, default=[0.5, 0.5, 1.0], metavar=("N", "E", "D"),
                   help="1/s^3; --course-law se3: the gain on the integral of e_v + e_x (Goodarzi), which is clamped at "
                        "2.5 per axis before it: the integral reaches ki x 2.5 m/s^2")
    g.add_argument("--course-se3-kr", type=float, default=12.0,
                   help="rad/s per rad; --course-law se3: the roll and pitch attitude error's gain on the body rates "
                        "(kR; the heading's is --course-se3-k-yaw)")
    g.add_argument("--course-se3-throttle", choices=["fc", "square"], default="fc",
                   help="--course-law se3: the thrust to the throttle stick. fc = through the FC's own throttle path "
                        "read from its dump (min_check, thr_mid / thr_expo, thrust_linear, the motor range: "
                        "aigp.control.fc_throttle, as ohio's throttle_curve), the motor's thrust ~ its output^"
                        "--course-se3-motor-exp; square = u_hover (c / g)^(1/2), which on Gollum's dump gives 3 %% too "
                        "little thrust at 1.4 g and 14 %% at 2 g (diagnostics/2026-11-11_se3_tracking_error)")
    g.add_argument("--course-se3-motor-exp", type=float, default=2.0,
                   help="--course-se3-throttle fc: the motor's thrust ~ (its output fraction)^this (gollum.yaml "
                        "thrust_exp 2.0, fit.thrust_chain)")
    g.add_argument("--course-se3-tilt-max-deg", type=float, default=50.0,
                   help="deg; --course-law se3: the cap on the commanded tilt. The table is planned below its own limit "
                        "(gen_traj --tilt-deg 45 less a 15 %% margin); this only bounds the feedback")
    g.add_argument("--course-se3-w-max-dps", type=float, default=300.0,
                   help="deg/s; --course-law se3: per-axis body rate cap in Se3Gains (default 300; raise up to 600-800 "
                        "inside a 1000 deg/s Betaflight rate profile for fast racing tables)")
    g.add_argument("--course-se3-thr-slew", type=float, default=0.0,
                   help="throttle/s; --course-law se3: throttle slew ceiling during SE(3) COURSE only (0 = inherit "
                        "--thr-slew; e.g. 2.0 keeps gentle 0.30/s on TAKEOFF/LAND while removing COURSE clipping)")
    g.add_argument("--course-se3-v-cap-factor", type=float, default=1.5,
                   help="--course-law se3: the speed guard (--v-cap) becomes at least this x the table's planned peak "
                        "speed. pq1's cap is v_cap_factor x its cruise, which knows nothing of a timed table")
    g.add_argument("--course-se3-drag", type=float, nargs=3, default=[0.243, 0.243, 0.0], metavar=("DX", "DY", "DZ"),
                   help="1/s; --course-law se3: the rotor drag fed forward (Faessler et al. 2018). 0.243 is Neel's fit of "
                        "Gollum's flights 0123-0185 (unvalidated); it must be the drag gen_traj planned with")
    g.add_argument("--course-se3-drag-kq", type=float, default=0.0,
                   help="1/m; --course-law se3: isotropic quadratic fuselage drag (-k_q |v| v) fed forward and used in "
                        "state prediction (0 = linear-only legacy default)")
    g.add_argument("--course-se3-ex-max", type=float, default=0.5,
                   help="m; --course-law se3: position error norm clamp in Se3Gains (default 0.5)")
    g.add_argument("--course-se3-ev-max", type=float, default=1.0,
                   help="m/s; --course-law se3: velocity error norm clamp in Se3Gains (default 1.0)")
    g.add_argument("--course-se3-int-sigma", type=float, default=2.5,
                   help="m/s; --course-law se3: Goodarzi integral saturation per axis (default 2.5; a_int_max = ki * sigma)")
    g.add_argument("--course-se3-tilt-pri", action="store_true", default=False,
                   help="--course-law se3: use Brescianini & D'Andrea (2018) tilt-prioritized quaternion attitude control "
                        "(decouples thrust-vector alignment from yaw twist; singularity-free through 180 deg)")
    g.add_argument("--course-se3-allow-inverted", action="store_true", default=False,
                   help="--course-law se3: allow inverted flight / Split-S (tilt > 90 deg, thrust cone relative to b3_ref "
                        "with c_min floor; automatically engages tilt-prioritized SO(3) attitude control)")
    g.add_argument("--course-se3-tilt-dev-max-deg", type=float, default=45.0,
                   help="deg; --course-law se3 --course-se3-allow-inverted: max feedback angular deviation from b3_ref")
    g.add_argument("--course-se3-k-yaw", type=float, default=1.0,
                   help="rad/s per rad; --course-law se3: the heading error's gain on the yaw rate (kR_yaw). At 3 the "
                        "yaw oscillated and grew on the Betaflight SITL (runs 0011, 0013: Betaflight answers a yaw stick "
                        "~3x larger and ~0.18 s late), saturated the mixer and airmode climbed the drone out; 1 flew "
                        "the course (0014, 0016)")
    g.add_argument("--course-se3-ff-lead-s", type=float, default=None,
                   help="s; --course-law se3: the reference's feedforward taken this far ahead of the errors, for "
                        "the attitude's lag. Default 0.25 with --fc-mode angle: 1 / level gain 5 (angle_level_strength "
                        "50) + 0.04 s dead time + the rate loop, fitted on the SITL; 0 struck gate 2 at 34 s (run 0015), "
                        "0.25 flew the course (0016). Default 0.05 with --fc-mode acro (no level loop): on Brian's plant "
                        "0.05 flew 0.23 m rms twice (0041, 0043), 0.10 0.24-0.25 m and struck 9t once (0040, 0042, 0044)")
    g.add_argument("--course-se3-ff-lead-yaw-s", type=float, default=0.15,
                   help="s; --course-law se3: the heading's feedforward lead, apart from --course-se3-ff-lead-s: "
                        "Betaflight's yaw is a rate stick, not ANGLE. Measured on the SITL (run 0028): the yaw follows "
                        "its reference 0.15 s late, roll and pitch their commands 0.25 s late; at 0.25 the nose ran "
                        "0.10 s ahead of the plan")
    g.add_argument("--course-se3-ff-lead-thrust-s", type=float, default=0.10,
                   help="s; --course-law se3: the collective thrust's feedforward lead (its direction keeps "
                        "--course-se3-ff-lead-s): the thrust is not ANGLE's, it follows its command 0.10 s late on the "
                        "SITL (the stick's delay and the motors' spool-up, runs 0030-0031). At 0.25 the drone came to "
                        "9t's top 0.4-0.7 m behind and low, and clipped it once (0031)")
    g.add_argument("--course", default="pq1", metavar="NAME",
                   help="THE COURSE (courses/NAME/course.json, onboard/seqlib/course.py): the fusion's map (--gate-map-file), guidance's "
                        "gates and spline (--course-knots) and the se3 table (--course-se3-table) all derive from it, and a named one "
                        "that is not the course's (by sha256) is refused. pq1 (default): PQ1's survey, what has always flown. A walked "
                        "course: tools/course/walked_course.py (Neel 2026-12-06)")
    g.add_argument("--course-knots", default="nominal",
                   help="the spline: a name in course_path.KNOTS -- nominal (pq1_knots.json, every flight so far) or "
                        "straight (the same with a straight lead-in before each gate, tools/make_straight_knots.py). "
                        "A plan yaw law then reads that spline's own plan file")
    g.add_argument("--yaw-plan", default=None,
                   help="the yaw plan --course-yaw plan / plan_occl / plan_stack / plan_localize reads (default: flight_client/pq1_yaw_plan.json / "
                        "pq1_yaw_plan_occl.json / pq1_yaw_plan_stack.json / pq1_yaw_plan_localize.json, each with _<knots> off the nominal spline)")
    g.add_argument("--course-yaw-handoff-s", type=float, default=0.5, help="s; handoff: the time gate on a lost gate")
    g.add_argument("--course-yaw-dps", type=float, default=45.0,
                   help="deg/s; handoff: the yaw reference's rate toward the next gate (20 until 2026-09-20 pm, 45 since; "
                        "capped by the tracker's yaw_rate_max 90). Flown with the rate feed-forward on, so the nose "
                        "follows rather than trailing by rate/kyaw")
    g.add_argument("--course-gates", type=int, default=23,
                   help="fly the path's first N gates instead of naming the knot: N = 1 .. the "
                        "path's own gate count (23 -- both laps, the stacked gate 9 counted twice), "
                        "and the stop knot is gate_(N-1). A longer path also needs longer limits, so "
                        "--max-flight-s is raised to at least 40 + 15 s a gate (the gates are ~12 m "
                        "apart, ~7 s at 1.8 m/s) and --max-session-s, if it is a limit at all, to "
                        "that + 180 s for the arm. Both appear in the run's config_provenance as "
                        "derived. DEFAULT 23 (2026-09-21): both laps, gate 1 crossed three times, "
                        "the whole qualified course. 0 = off, --course-stop-after-gate as given. With "
                        "both a count and a knot the HIGHER layer flies (flag > attempt > profile > "
                        "autonomy.yaml > default) and the record says so; both from one layer is "
                        "refused. This was `--gates N` "
                        "in gate_hover.sh until 2026-09-20, where the off-by-one and the timing "
                        "heuristic lived in shell and the log recorded gate_5 with no record that "
                        "six had been asked for")
    g.add_argument("--course-stop-after-gate", default="",
                   help="knot name (gate_0 .. gate_22): stop --course-stop-past-m past it instead of flying both laps")
    g.add_argument("--course-stop-past-m", type=float, default=2.0)
    g.add_argument("--course-timeout-s", type=float, default=600.0,
                   help="s; land if the course is not complete (420 until 2026-09-21; 600 = the 10 min a course "
                        "attempt may take, with runs/course.yaml's max_flight_s 600)")
    g.add_argument("--course-corridor-m", type=float, default=4.0,   # 4.0 = what Gollum 0185 flew (2026-09-22), the default since 2026-09-24 (2.5 through 0192)

                   help="land when the estimate is further than this from the path (a real excursion "
                        "or a jumped estimate). 2.5 since 2026-09-19 and every flight since has used "
                        "it -- but only because the run yaml said so; this default stayed at 2.0 until "
                        "2026-09-20, "
                        "which is UNDER the p90 cross-track (2.50 m) of the runs that were flown")
    # A lost track in COURSE (2026-09-22, owner). Until then the course flew on through a gap on
    # the IMU until the corridor or the fence landed it, and `--gate-map-reloc land` landed
    # nothing in COURSE (the relocaliser only logs its hypothesis there): a run whose track had
    # gone was a run that dead-reckoned into a landing. `hold`: stop where the estimate is,
    # sweep the camera about the course's heading, and re-engage the tracker at the arc length
    # it left when ranged fixes are accepted again.
    g.add_argument("--course-lost", choices=["fly_on", "hold"], default="fly_on",
                   help="COURSE with no accepted map fix for --course-lost-after-s: fly_on (default; the flown "
                        "behaviour: dead-reckon inside the corridor and the fence) or hold (hover on the estimate, "
                        "sweep the camera +-(--course-lost-yaw-span-deg) about the heading at --course-lost-yaw-dps, "
                        "resume at the same arc length after --course-lost-resume-k accepted ranged fixes within "
                        "1 s, land after --course-lost-max-s still lost)")
    g.add_argument("--course-lost-land-s", type=float, default=0.0,   # 0 since 2026-11-18 (owner: nothing stops a flight); 10 = what Gollum 0185 flew (2026-09-22)

                   help="s without an accepted map fix in COURSE before the run lands (0 = off, the default "
                        "since 2026-11-18: lost fixes only raise a loud, rate-limited ERROR and the course law "
                        "flies on the estimate; 10 was the 0185 flight value). Until 2026-09-22 nothing acted on a lost track in COURSE: past sigma_h 6 m "
                        "the fusion fuses nothing more, --gate-map-reloc land lands nothing there, and the run "
                        "dead-reckoned until the corridor, the fence, the cap or the timers. Independent of "
                        "--course-lost hold, which governs while it holds")
    g.add_argument("--course-lost-after-s", type=float, default=3.0,
                   help="s without an accepted map fix before the hold; clean course runs' longest silences "
                        "were 2.0-3.3 s (0108-0116, 0134), so a good run may hold once for a second")
    g.add_argument("--course-lost-resume-k", type=int, default=2,
                   help="accepted RANGED fixes within 1 s that end the hold")
    g.add_argument("--course-lost-yaw-dps", type=float, default=15.0, help="deg/s of the sweep")
    g.add_argument("--course-lost-yaw-span-deg", type=float, default=90.0,
                   help="deg either side of the heading the course had when it was lost; the sweep reverses there")
    g.add_argument("--course-lost-max-s", type=float, default=15.0,
                   help="s of hold before it lands anyway: a hover on a dead-reckoned estimate is a hover on a "
                        "drifting one")
    g.add_argument("--circle-radius", type=float, default=0.0,
                   help="m; > 0 flies a circle from the hover point after the hover (--law hover)")
    g.add_argument("--circle-mode", choices=["follow", "track"], default="follow",
                   help="follow: the reference is the drone's projection, speed by progress (CircleFollower); "
                        "track: a clock-driven reference (CircleReference)")
    g.add_argument("--circle-speed", type=float, default=0.5, help="m/s along the circle")
    g.add_argument("--circle-timeout-x", type=float, default=3.0,
                   help="land if the circle is not complete after this multiple of its nominal time")
    g.add_argument("--circle-laps", type=float, default=1.0)
    g.add_argument("--circle-dir", choices=["right", "left"], default="right",
                   help="the turn: right = clockwise from above, left = anticlockwise")
    g.add_argument("--circle-centre", choices=["right", "left", "back", "front"], default=None,
                   help="where the centre is, --circle-radius from the hover point off the nose. Default: the side "
                        "of the turn, so the first motion is straight ahead. `back` starts the lap sideways and "
                        "keeps a gate ahead of the pad in the camera the whole way round (a 2 m radius on a gate "
                        "4.4 m ahead: 4.4-8.4 m, within 17 deg; beside the pad it would swing to 42 deg, out of "
                        "the +-37 deg frame), which a circle on --gate-source needs: the lap is checked against "
                        "the camera's field before it is flown")
    g.add_argument("--circle-ramp-s", type=float, default=2.0, help="speed ramp at each end")
    g.add_argument("--circle-yaw", choices=["fixed", "tangent", "centre"], default="fixed",
                   help="fixed: no yaw at all; tangent: nose along the motion; centre: nose at the centre")
    g.add_argument("--sysid-arm", choices=["fwd", "back", "left", "right"], default=None,
                   help="the sysid box test (--law hover, runs/sysid.yaml): after the hover, position STEPS of "
                        "--sysid-step-m along this arm off the nose and back, then hover and land. One arm a run")
    g.add_argument("--sysid-step-m", type=float, default=0.5, help="m: the step's size")
    g.add_argument("--sysid-hold-s", type=float, default=6.0, help="s held at each end of a step")
    g.add_argument("--sysid-reps", type=int, default=2, help="out-and-back pairs in one run")
    g.add_argument("--gate-hold-m", type=float, default=0.0,
                   help="m; > 0 holds this far in front of the gate in view after the hover (gate_hold.py, "
                        "METHOD 6.6; --law hover)")
    g.add_argument("--gate-source", choices=["none", "fake", "camera"], default="camera",   # what Gollum 0185 flew (2026-09-22), the default since 2026-09-24

                   help="where sightings come from, from engage on the pad: camera = the board's camera "
                        "through the detector (CameraGateSource); fake = a gate --gate-range-m ahead, seen "
                        "from the estimate (laptop and dry runs). Any source puts the gate into the ESKF "
                        "and takes the barometer out of the loop")
    g.add_argument("--gate-range-m", type=float, default=6.0,
                   help="m; the pad's distance to the gate: the anchor's hold distance when --gate-hold-m is 0 "
                        "and the centre of the detector's accepted range window [0.6, 1.6] x this. Under "
                        f"{PAD_SQUARE_MIN_M:.1f} m the pad sees no whole square (--gate-latch-partial)")
    g.add_argument("--gate-latch-partial", action="store_true",
                   help="let the landmark latch on partial fits that carry the height (the opening's two "
                        "members and its top or bottom edge as lines), not only on whole-square fits: needed "
                        f"with --gate-source camera from a pad under {PAD_SQUARE_MIN_M:.1f} m, where the level "
                        "camera sees the ring's bottom member at its principal point and the members running "
                        "off the top of the frame (METHOD 6.6 item 4). Members-only partials never latch")
    g.add_argument("--gate-fake-partial", action="store_true",
                   help="--gate-source fake: report the fake sightings as complete partial fits, so the latch "
                        "on them (--gate-latch-partial) runs on the laptop")
    g.add_argument("--cam-dt-ms", type=float, default=0.0,
                   help="ms the frame was really exposed AFTER its capture stamp (negative: before); autonomy.yaml's cam_dt_ms")
    g.add_argument("--camera-fps", type=int, default=0,
                   help="the camera pipeline's frame rate for this run (the IMX477's 1920x1080 mode goes up to "
                        "60; Argus runs it at any lower rate); 0 = the board's camera config (sysid_logger.yaml camera.fps, autonomy.yaml camera:). "
                        "The detector takes the newest frame off a leaky tap either way; PREFLIGHT wants 0.8x of it "
                        "in 1 s")
    g.add_argument("--gate-tap-width", type=int, default=960,
                   help="px; run the detector on frames scaled to this width (0 = the full 1920): the "
                        "intrinsics scale with it (DET_CALIB_FRAME_W)")
    g.add_argument("--gate-min-area-px", type=float, default=3000.0, help="smallest red blob the detector fits")
    g.add_argument("--gate-hold-above-m", type=float, default=-1.0,
                   help="m; hold this far above the opening centre (-1 = 0.25 under a 2.5 m hold, where the "
                        "opening's top edge has to stay in frame for the height, METHOD 6.6 item 3; else 0)")
    g.add_argument("--gate-hold-s", type=float, default=20.0, help="how long to hold once at the hold point")
    g.add_argument("--gate-latch-k", type=int, default=10, help="consistent sightings that latch the landmark")
    g.add_argument("--gate-acquire-s", type=float, default=40.0, help="land if nothing latched in this long (10 until 2026-09-21, never flown; 40 is what 0160-0192 flew)")
    g.add_argument("--gate-stale-s", type=float, default=1.0, help="no sighting this long: velocity hold only")
    g.add_argument("--gate-lost-s", type=float, default=3.0, help="no sighting this long: land")
    g.add_argument("--gate-approach-mps", type=float, default=0.3, help="reference speed from the hover point")
    g.add_argument("--gate-timeout-s", type=float, default=90.0, help="land if the phase is not complete")
    g.add_argument("--gate-transit-m", type=float, default=0.0,
                   help="m; > 0: after the hold (held --gate-hold-s and settled) fly straight through the opening "
                        "to this far behind it, turn, and re-hover (GateHold.begin_transit); 0 = land after the hold")
    g.add_argument("--gate-transit-mps", type=float, default=0.5,
                   help="m/s; the reference's speed through the gate and to the re-hover point. The gate is out of "
                        "frame from ~2.4 m before it until the turn is done: IMU-only, so not slower than needed")
    g.add_argument("--gate-turn-deg", type=float, default=180.0,
                   help="deg; the turn at the exit point, positive right (clockwise from above); 180 faces the "
                        "gate's back, which puts it in frame again for the re-hover")
    g.add_argument("--gate-turn-dps", type=float, default=30.0, help="deg/s; the yaw reference's rate in the turn")
    g.add_argument("--gate-turn-start-m", type=float, default=1.0,
                   help="m; start the turn once the reference is this far past the opening, still moving (-1 = at "
                        "the exit point, after the move). The turn is what brings the gate back into frame, and "
                        "standing at the exit point through it is dead reckoning: on the toy at 0.5 m/s the turn "
                        "at the exit is 14.8 s blind and 3.8 m of drift, from 1 m past the plane 9.9 s and 2.4 m")
    g.add_argument("--gate-rehover-behind-m", type=float, default=-1.0,
                   help="m; the re-hover point's distance behind the opening centre (-1 = the exit point, "
                        "--gate-transit-m). Facing the gate it must sit inside the detector's range window")
    g.add_argument("--gate-rehover-right-m", type=float, default=0.0,
                   help="m; the re-hover point's offset to the right of the opening centre, as the transit looks")
    g.add_argument("--gate-rehover-s", type=float, default=10.0, help="s; how long to hold at the re-hover point, then land")
    g.add_argument("--gate-settle-m", type=float, default=0.15, help="m; the hold counts as settled within this of the reference")
    g.add_argument("--gate-settle-mps", type=float, default=0.2, help="m/s; ... and under this speed")
    g.add_argument("--gate-settle-deg", type=float, default=10.0, help="deg; ... and with the yaw within this of the reference")
    g.add_argument("--gate-settle-s", type=float, default=1.0, help="s; ... for this long running")
    g.add_argument("--gate-settle-timeout-s", type=float, default=15.0,
                   help="s; land if the hold has not settled this long after --gate-hold-s")
    g.add_argument("--gate-blind-margin-s", type=float, default=3.0,
                   help="s; added to the plan's nominal time for the anchor's blind budget: no sighting by then -> land")
    g.add_argument("--gate-map", action="store_true", default=True,   # what Gollum 0185 flew (2026-09-22), the default since 2026-09-24

                   help="match every sighting to the PQ1 map's 11 openings and fuse them all (flight_client/map_fusion); "
                        "needs a --gate-source; instead of --gate-hold-m")
    g.add_argument("--gate-map-reloc", choices=["land", "snap"], default="land",
                   help="when the map fusion is lost and a hypothesis survives: land (default) or snap the pose")
    g.add_argument("--gate-map-lost-sigma", type=float, default=6.0, help="m, horizontal sigma past which single gates are not matched")
    g.add_argument("--gate-map-lost-exit-frames", type=int, default=3,
                   help="the way out of LOST without a snap (map_fusion._lost_exit; 0 = off, lost is a latch, what flew to "
                        "2026-11-22): when a lost frame's ranged sightings with a normal match openings UNIQUELY under the "
                        "filter's own covariance (the best joint assignment inside the usual gate, every other "
                        "--gate-map-lost-exit-margin NIS worse), on this many such frames implying the same pose, they are "
                        "fused through the normal path. An ambiguous frame abstains; bearings and partial rows never open "
                        "it. Changes nothing before the filter first goes lost")
    g.add_argument("--gate-map-lost-exit-margin", type=float, default=13.8,
                   help="NIS by which every other assignment must fit worse for the lost exit (13.8: a likelihood ratio of 1000)")
    g.add_argument("--gate-map-init-gate", default="1", help="the gate the drone is placed facing: the start pose comes from its first clean sighting on the pad ('' = the start box only)")
    g.add_argument("--gate-map-att-couple", type=float, default=1.0,
                   help="the attitude's share of each map fix's correction (map_fusion att_couple: 1 = the full Kalman gain, as "
                        "flown; 0 = a fix moves the position and velocity only)")
    g.add_argument("--gate-map-tau-c", type=float, default=0.0, help="s, correlation window of the fix deweighting (0: off, the default since 2026-09-21: every course flight since 0081 flew 0; 1.0 before)")
    g.add_argument("--gate-map-view-corr", action="store_true",
                   help="within --gate-map-tau-c, an earlier fix of the gate counts by how alike its view is (the error's "
                        "measured correlation, map_fusion.cpp view_rho), not as one whole fix. C++ fusion only")
    g.add_argument("--no-gate-map-view-corr", dest="gate_map_view_corr", action="store_false", default=None,
                   help="--gate-map-view-corr off, over a profile that turns it on (runs/course.yaml, runs/gazebo_se3.yaml)")
    g.add_argument("--gate-map-view-rho", default=None,
                   help="with --gate-map-view-corr: its correlation model 'PEAK,DEG,LNR[,FLOOR]' (map_fusion.cpp view_rho: rho = "
                        "FLOOR + (PEAK - FLOOR) exp(-0.5 ((dtheta / DEG)^2 + (dln r / LNR)^2)) between two views of a gate). Not "
                        "given: 0.7,3.5,0.5,0 (V3's fixes of 0062-0071, 2026-11-05)")
    g.add_argument("--gate-map-view-rho-cross", type=float, default=None,
                   help="with --gate-map-view-corr and --gate-map-partial: the weight in [0, 1] of a pair from different "
                        "detectors (a main-net fix and a GSC partial row) in view_rho. Not given: 1")
    g.add_argument("--gate-map-view-rho-pp", type=float, default=None,
                   help="with --gate-map-view-corr and --gate-map-partial: the weight in [0, 1] of a pair of two partial rows "
                        "(0: their shared error left to the ColoredBias states). Not given: 1 (counted, as the count rule does)")
    g.add_argument("--gate-map-view-rho-partial", type=float, default=None,
                   help="with --gate-map-view-corr and --gate-map-partial: the correlation of any pair that involves a GSC "
                        "partial row, in [0, 1], in place of the view model (< 0: the view model). Not given: 1 (GSC's errors "
                        "measured ~0.95 correlated at every view of a gate on 0135 / 0200: a partial row counted as the count "
                        "rule counts it, by the share of its directions; diagnostics/2026-12-06_fusion_ab)")
    g.add_argument("--gate-map-bearing-range-ratio", type=float, default=0.0,
                   help="> 1 (e.g. 1.5): a BEARING-ONLY sighting whose length is a PnP range (methods *solvepnp "
                        "and v2+pnp*: the far bound's and the normal rule's demotions) is not matched to an "
                        "opening it puts more than this many times nearer or further than the estimate does "
                        "(status no_match). 0 (default, what flew through 0185): a bearing is matched on its "
                        "direction alone, so a far gate behind a near one on the same ray can be fused as the "
                        "near one (the 50 deg racing line's gate 5, rung 2 2026-10-14: a 35.5 m fit fused at "
                        "9.8 m, the estimate moved 0.7 m). Not flown")
    # ---- GPN's fusion (ported from checkpoint/2026-11-05's map_fusion.py into both fusions, the C++ one included: --native-est
    # on, the ROS graph). EVERY ONE OFF BY DEFAULT: without them the fusion is what flew, bit for bit. --gate-map-preset gpn
    # turns on the set GPN was scored with (each still overridable); the map file and the course knots stay per run.
    g.add_argument("--gate-map-preset", choices=["none", "gpn"], default="none",
                   help="gpn: the fusion GPN was scored with (the anygap tables, frodo 0200 / gollum 0127 / 0135), i.e. "
                        "--gate-map-partial --gate-map-partial-map-sigma 0.055 --gate-map-alias-consider "
                        "--gate-map-stack-kind-assoc --gate-map-point mid --gate-map-main-sigma-hv measured --gate-map-floors "
                        "measured --gate-map-row-cov --gate-map-near-field-m 2.0 --gate-map-capture-epochs --gate-map-oosm-s 0.15, each "
                        "option given "
                        "explicitly still winning. none (default): every option at its own default (what flew)")
    g.add_argument("--gate-map-near-field-m", type=float, default=None,
                   help="m (default 0, off: what flew): a bearing-only sighting matched to a gate the estimate puts within this is "
                        "not fused (status near_field): flying through that gate, what the camera sees of it is not its centre "
                        "(map_fusion near_field_m; 2.0 in GPN's fusion)")
    g.add_argument("--gate-map-capture-epochs", action="store_true", default=None,
                   help="each capture epoch of a frame's sightings scored and fused in its own rewind, oldest first, and an "
                        "epoch older than one a fix was already fused at refused (status late) instead of erasing that newer "
                        "fix (map_fusion capture_epochs, gsc-integrate). Off (default): the frame at its first sighting's epoch")
    g.add_argument("--gate-map-oosm-s", type=float, default=None,
                   help="s (default 0, off; 0.15 in --gate-map-preset gpn; needs --gate-map-capture-epochs): OUT-OF-SEQUENCE "
                        "fusion. A row captured at most this long before an epoch already fused is fused where it was captured "
                        "and every later row of the window offered again, oldest first -- what in-order delivery gives -- "
                        "instead of being refused late (map_fusion oosm_s). The rows offered again are logged again in "
                        "mapgate, status 'redo:<status>'; each supersedes the earlier record of the same row")
    g.add_argument("--gate-map-partial", action="store_true", default=None,
                   help="fuse RANK-k PARTIAL sightings (map_fusion.Partial, GSC's rows: the subspace its solver observed and its "
                        "covariance; eskf15.update_landmark_body_partial, chi2_k 99 %% gate; a 9t/9b alias fused as the stack's "
                        "mixture, never as one member). Python and C++ fusion alike (the ROS estimator takes Sighting.part_k > 0 "
                        "rows with it, drops them without). Off (default): a sighting's partial is never read")
    g.add_argument("--gate-map-alias-consider", action="store_true", default=None,
                   help="with --gate-map-partial: every stack-mixture update treats the stack channel (position, velocity, accel "
                        "bias along the stack axis) as Schmidt consider states (map_fusion alias_consider)")
    g.add_argument("--gate-map-stack-kind-assoc", action="store_true", default=None,
                   help="with --gate-map-partial: a stack row is associated only inside its stack (an alias only to the stack "
                        "mixture, an image-named member only to that member; map_fusion stack_kind_assoc)")
    g.add_argument("--gate-map-partial-map-sigma", type=float, default=None,
                   help="m, with --gate-map-partial: the partial updates' isotropic map term (default: MapFusion's 0.15)")
    g.add_argument("--gate-map-partial-tau", type=float, default=None,
                   help="s, with --gate-map-partial: the partial rows' OU correlation time as a covariance factor "
                        "(1 + rho) / (1 - rho) per track (map_fusion partial_tau_s). Turns the default bias states off")
    g.add_argument("--gate-map-partial-corr", default=None, metavar="TAU,ETA|off",
                   help="with --gate-map-partial (ON by default there: 0.454,0.25, the real-flight fit; 'off' turns it off; "
                        "--gate-map-partial-tau turns the default off): the partial rows' correlated error estimated as "
                        "ColoredBias filter states (map_fusion partial_corr_tau_s / _eta)")
    g.add_argument("--gate-map-partial-corr-map", choices=["iso", "white", "bias"], default=None,
                   help="with the bias states: where the map's error goes in a partial row (map_fusion partial_corr_map; "
                        "default iso)")
    g.add_argument("--gate-map-partial-corr-consider", action="store_true", default=False,
                   help="with the bias states: Schmidt consider states (carried, never corrected)")
    g.add_argument("--gate-map-stack-margin", type=float, default=None,
                   help="with --gate-map-partial: the stack tie-break in NIS (default: MapFusion's 13.8; <= 0: the state-nearer "
                        "member)")
    g.add_argument("--gate-map-sigma-hv", default=None,
                   help="with --gate-map-partial: the partial updates' map term as the map's world-frame error 'H,V' m or "
                        "'measured' (map_fusion.MAP_SIGMA_HV_MEASURED). Not typed: 'measured' with --gate-map-partial. 'off': the "
                        "isotropic --gate-map-partial-map-sigma")
    g.add_argument("--gate-map-point", choices=["as_is", "mid"], default=None,
                   help="the point every fix and the map are compared at (map_fusion POINTS). as_is (default): every fix as "
                        "published, what flew. mid: every FACE fix (the 8-corner PnPs) moved 0.05 m along its gate normal away "
                        "from the camera to the gate's mid-plane centre, the point GSC, the amodal pose and the camera-fitted "
                        "map use, before the pad pitch, the start pose and the fusion")
    g.add_argument("--gate-map-file", default="survey",
                   help="the map the FUSION uses: 'survey' (default: course_map_pq1.json, what flew), 'cam' "
                        "(course_map_pq1_cam.json, camera bundle-adjusted without 0185, mid-plane centres) or a json path. "
                        "Only the fusion's: guidance's spline (--course-knots) and its gate planes stay on course_map_pq1.json "
                        "(checkpoint/2026-11-05's race_path gate_map coupling is not ported)")
    g.add_argument("--gate-map-main-sigma-hv", default=None,
                   help="the fixed (and --gate-map-pose-cov) model's map term as 'H,V' m or 'measured' "
                        "(map_fusion.MAP_SIGMA_HV_MEASURED, rotated into the body each frame) in place of the isotropic map_sigma "
                        "0.5 (0.15 with --gate-map-pose-cov). off (default): the isotropic term, what flew")
    g.add_argument("--gate-map-floors", default=None, choices=("off", "measured", "method"),
                   help="the fixed model's floors (r_floor along the ray, t_floor across): off (default) 0.30 / 0.20 m; measured: "
                        "map_fusion.FLOORS_MEASURED (0.041 / 0.011 m); method: map_fusion.FLOORS_BY_METHOD per detector method")
    g.add_argument("--gate-map-bearing-floor", default="fixed", choices=("fixed", "measured"),
                   help="with --gate-map-floors measured, the across-ray floor under a BEARING row: fixed (default) the fixed "
                        "model's 0.20 m (Noise bearing_t_floor); measured: the measured t_floor")
    g.add_argument("--gate-map-v3-floors", default="off", choices=("off", "measured"),
                   help="the cascade's V3 rows ('v3/...') on V3's own measured floors (map_fusion.FLOORS_V3). Off (default)")
    g.add_argument("--gate-map-row-cov", action="store_true", default=None,
                   help="the fixed model honours a ranged sighting's own measured covariance as a lower bound on its along- and "
                        "across-ray sigmas (map_fusion Noise row_cov). Off (default)")
    # the preset's switches turned back off under --gate-map-preset gpn (--no-gate-map-row-cov ...): the same dest, None = not given
    for _flag in ("partial", "alias-consider", "stack-kind-assoc", "row-cov", "capture-epochs"):
        g.add_argument("--no-gate-map-" + _flag, dest="gate_map_" + _flag.replace("-", "_"), action="store_false", default=None,
                       help="--gate-map-%s off (for --gate-map-preset gpn)" % _flag)
    g.add_argument("--gate-map-states", action="store_true", default=False,
                   help="each opening's map error as a filter state (map_fusion map_states; needs --gate-map-main-sigma-hv). "
                        "NOT FOR FLIGHT: p is then in the gauge of the corrected map, which guidance does not fly. Off (default)")
    g.add_argument("--gate-map-pose-cov", action="store_true", default=False,
                   help="weight every ranged fix by ITS OWN measured pose covariance instead of the fixed model "
                        "(flight_client/pose_uncertainty.py: the corners' noise through the PnP Jacobian; "
                        "map_fusion.Noise.pose_cov). Off (default): the fixed model, bit for bit what flew 0185. A fix with "
                        "no measured covariance (a bearing, a fit with no corners and no partial sigma) keeps the fixed model")
    g.add_argument("--gate-map-cov-noise", default="flight_client/corner_noise_pq2.json",
                   help="--gate-map-pose-cov: the measured corner-noise file (repository-relative or absolute)")
    g.add_argument("--gate-map-cov-scale", type=float, default=1.0,
                   help="--gate-map-pose-cov: multiplies the measured covariance (1: as calibrated)")
    g.add_argument("--gate-map-cov-floor-m", type=float, default=0.05,
                   help="m, --gate-map-pose-cov: added in quadrature to every axis (lens, shutter, lever-arm errors the corner noise lacks)")
    g.add_argument("--gate-map-cov-map-sigma", type=float, default=0.15,
                   help="m, --gate-map-pose-cov: the map's own error, added in quadrature (the fixed model's map_sigma is 0.5)")
    g.add_argument("--gate-map-cov-normal-floor-deg", type=float, default=3.0,
                   help="deg, --gate-map-pose-cov: the least sigma a measured normal is fused with (3: the true normal "
                        "error of ranged fixes <= 6 m is 1.4-1.8 deg median, 3-5 p90, against 0.5-0.85 claimed; 0.5 until "
                        "2026-10-22 tilted the attitude and left V3 1 m off at gate 9; map_fusion.Noise)")
    g.add_argument("--no-start-pose-check", action="store_true",
                   help="--gate-map: fly even when the start pose from gate 1 is outside the limits below (or never "
                        "came), so from a map origin nothing has checked: the bench's and the simulator's, not a way past a refusal "
                        "on the pad. By default the sequence refuses the takeoff on the pad (2026-09-18): a drooped camera "
                        "reads the height ~1.8 m wrong from the start box and nothing airborne would see it")
    g.add_argument("--start-max-ne-m", type=float, default=1.5,
                   help="m; the start pose's |N| and |E| from gate 1 (the start box is the origin; the fence box margin)")
    g.add_argument("--start-max-back-m", type=float, default=2.0,
                   help="m; how far BEHIND the start box (N < 0) the start pose may be (the fence reaches as far)")
    g.add_argument("--start-max-d-m", type=float, default=0.3,
                   help="m; the start pose's |D| (the pad is the floor: 0.10-0.14 m on the replays of 0081-0085)")
    g.add_argument("--start-max-heading-deg", type=float, default=10.0,
                   help="deg; the start pose's |heading| (nose north at gate 1; -4..8 on the replays)")
    g.add_argument("--pad-max-range-m", type=float, default=12.0,
                   help="m; the furthest sighting of the start gate the pad uses, for the camera pitch and for the start pose "
                        "(gate 1 was 8 m from PQ1's start box). Raise it when a course's first gate stands further than this "
                        "from the pad: no sighting of it is used otherwise, so the pad never gets a pitch or a start pose")
    g.add_argument("--pad-max-reproj-px", type=float, default=None,
                   help="px; the pad rule's reprojection bar for a classical sighting of gate 1 (the start pose and the pad "
                        "pitch; default 1.0, map_fusion.PAD_MAX_REPROJ_PX; v2's own bar is 2.0). Above 1.0 only in the "
                        "simulator (--fake): Gazebo's whole gate 1 solves at 1.9-2.2 px, so with the camera tilted up 10-20 "
                        "deg (the gate wholly in the picture, not cut by its bottom edge) no start pose ever came "
                        "(diagnostics/2026-11-12_camera_tilt)")
    g.add_argument("--camera-pitch", choices=["pad", "file"], default=None,
                   help="the camera's pitch measured on the pad at each start, armed at idle before the ramp, from "
                        "gate 1 (--gate-map) or the single gate (the box; --pad-gate-height) (METHOD 5.4; the "
                        "default with the camera), or the calibration file's camera_tilt_deg (the default with the "
                        "fake source)")
    g.add_argument("--pad-gate-height", type=float, default=GATE_CENTRE_ABOVE_FLOOR_M,
                   help="m, the single gate's opening centre above the pad's floor, for --camera-pitch pad without "
                        "--gate-map (default: a course gate on its stand; the map carries gate 1's)")
    g.add_argument("--pad-pitch-frames", type=int, default=15, help="frames of gate 1 the pad pitch is the median of")
    g.add_argument("--pad-camera-height", type=float, default=None,
                   help="m, the lens above the floor on the pad (default: the drone's pad_camera_height_m)")
    g.add_argument("--pad-pitch-max-deg", type=float, default=10.0,
                   help="deg; refuse the takeoff when the measured tilt is further than this from "
                        "--pad-pitch-mount-deg (the mount has flopped)")
    g.add_argument("--pad-pitch-mount-deg", type=float, default=None,
                   help="deg up; the camera mount's own tilt, which --pad-pitch-max-deg is measured from. Unset "
                        "(default): --camera-tilt-planned-deg when the run names one (a camera mounted 25 deg up for the "
                        "25 deg table is checked about 25, not refused as flopped), else 0 (every mount flown before the "
                        "tilt ladder: Gollum's reads -2.2 to +3.4; the check is |tilt| <= max). Set it only for a mount "
                        "whose tilt differs from the planned one")
    g.add_argument("--camera-tilt-planned-deg", type=float, default=None,
                   help="deg up; --course-law se3: the camera tilt the heading table was planned for (yaw_se3.py). Picks the "
                        "table of that tilt (courses/pq1/traj_loop21_yaw_tilts.json) unless --course-se3-table names one, "
                        "which must then be planned for the same tilt; refused if no table exists for it. The pad "
                        "refuses the takeoff when the tilt it measures is further than --pad-tilt-tol-deg from it, and the startup "
                        "blind-start check judges the camera at this tilt (not the calibration's). "
                        "Unset (default): no table is picked, no such check is made, and the blind-start check uses the "
                        "calibration's tilt")
    g.add_argument("--pad-tilt-tol-deg", type=float, default=2.5,
                   help="deg; with --camera-tilt-planned-deg: refuse the takeoff when the pad-measured camera tilt differs from "
                        "the planned one by more than this (half the 5 deg step between tables), in addition to "
                        "--pad-pitch-max-deg")
    g.add_argument("--pad-pitch-iqr-deg", type=float, default=0.5,
                   help="deg; refuse the takeoff when the pad frames spread wider (the drone moved; 0.02-0.12 on 0091-0099)")

    g = ap.add_argument_group("mission")
    g.add_argument("--engage-hold-s", type=float, default=0.5,
                   help="override on this long, with the sticks echoed, before the ramp")
    g.add_argument("--hover-alt", type=float, default=1.35, help="metres above the pad (gate height)")
    g.add_argument("--climb-mps", type=float, default=0.3)
    g.add_argument("--hover-s", type=float, default=4.0, help="s held at hover_alt before the next phase (3 until 2026-09-21; 4 = the course's hover, 0192)")
    g.add_argument("--descent-mps", type=float, default=0.3)
    g.add_argument("--hover-alt-steps", default=None,
                   help="m, comma-separated: the altitude profile HOVER flies instead of holding --hover-alt. "
                        "--hover-step-s at --hover-alt first, then the reference slews to each step in turn at "
                        "--climb-mps / --descent-mps, dwells --hover-step-s there, and goes round again after the "
                        "last, until --hover-s or a land rule (hover_pack.yaml: throttle above and below the hover "
                        "through a pack). Every step over 0.5 m and under --fence-up. Default: none, the constant")
    g.add_argument("--hover-step-s", type=float, default=20.0, help="s at each step of --hover-alt-steps")
    g.add_argument("--face-init-gate", action="store_true",
                   help="opt-in: actively yaw HoverController and Se3Tracker toward --gate-map-init-gate while >= 1.0 m away "
                        "(for confined practice-cage hovers so lateral drift keeps the gate centred in camera FOV)")
    g.add_argument("--no-face-init-gate", dest="face_init_gate", action="store_false", default=None,
                   help="--face-init-gate off, over a profile or run file that turns it on")

    g = ap.add_argument_group("limits and timing")
    g.add_argument("--preflight-every-s", type=float, default=1.0)
    g.add_argument("--level-tol-deg", type=float, default=5.0)
    g.add_argument("--pid-profile", type=int, default=2,
                   help="the FC PID profile PREFLIGHT requires, 0-based as the CLI counts (the Configurator "
                        "shows it +1): 2 = the vendor's 8\" tune; profiles 0/1 are other frames' tunes with "
                        "vbat_sag_compensation 142/30")
    g.add_argument("--moved-dps", type=float, default=15.0, help="WAIT_ARM: gyro above this = moved")
    g.add_argument("--moved-mps2", type=float, default=2.0, help="WAIT_ARM: ||a| - g| above this = moved")
    g.add_argument("--pad-tol-m", type=float, default=0.3, help="engage only this close to the arm height")
    g.add_argument("--min-cell-v", type=float, default=3.4,   # 3.4 = what Gollum 0185 flew (2026-09-22), the default since 2026-09-24 (3.6 through 0192)
                   help="the pad's floor per cell: PREFLIGHT and the engage refuse under it. No floor in flight "
                        "since 2026-10-26 (owner): 0185 landed under it, but one 1 Hz sample sagging under load "
                        "(19.27 V on a ~23 V pack, sim run 0022) ended a run with the pack nowhere near flat")
    g.add_argument("--cells", type=int, default=6,   # 6 = what Gollum 0185 flew (2026-09-22), the default since 2026-09-24 (0 = infer, through 0192)

                   help="the pack's cell count for the battery rule (0 = infer ceil(V_pad / 4.25) as before "
                        "2026-09-22). Inferred, a pad read over 25.5 V made a 6S pack '7S' and the in-flight "
                        "floor 23.8 V loaded -- a landing seconds after liftoff -- and a read under 21.25 V "
                        "made it '5S', a floor of 17 V, no protection. The fleet is 6S: pin 6 in the attempt")
    g.add_argument("--min-imu-hz", type=float, default=40.0)
    g.add_argument("--max-tilt-deg", type=float, default=60.0)
    g.add_argument("--max-tilt-persist-s", type=float, default=0.0,
                   help="s the FC's tilt must stay over --max-tilt-deg before the KILL (0 = one sample, what every "
                        "flight has flown). A SIMULATOR's racing run only (--sim-lift-bounds): the racing line peaks at 54 deg "
                        "of max(|roll|, |pitch|), the kill's measure, against the flown single-sample 60, so its "
                        "profile flies 70 deg held 0.1 s (diagnostics/2026-10-14_racing_line_timed_for_gollum)")
    g.add_argument("--stall-s", type=float, default=0.5,
                   help="s without the FC's attitude or an IMU sample in the air before no law flies (level at the hover throttle); with "
                        "--fc-mode angle also the age of the control loop's last command at which the transmitter levels by itself")
    g.add_argument("--rate-stall-s", type=float, default=0.2,
                   help="--fc-mode acro: the age of the control loop's last command, and of the estimate, at which the drone is levelled "
                        "on the FC's own attitude at the hover throttle (2026-12-07). Shorter than --stall-s because a repeated RATE "
                        "command goes on turning the drone, where a repeated ANGLE command holds a bank")
    g.add_argument("--max-flight-s", type=float, default=600.0,
                   help="s from takeoff before the run lands (600 = the 10 min a course attempt may take; the "
                        "default was 60 until 2026-09-22, owner). autonomy.yaml and the profiles layer over it")
    g.add_argument("--v-cap", type=float, default=3.0,
                   help="m/s: land (course) or kill (hover) above this. An ABSOLUTE FLOOR -- on "
                        "the course the effective cap is max(this, --v-cap-factor x --course-cruise), "
                        "because the bar that matters is headroom over the speed being flown")
    g.add_argument("--v-cap-factor", type=float, default=3.0,   # 3 = what Gollum 0185 flew (2026-09-22), the default since 2026-09-24 (2 through 0192)

                   help="the course's speed cap as a multiple of --course-cruise. 3.0 against a "
                        "1.8 m/s cruise was 1.67x, and only 3 %% over the fastest sample ever "
                        "recorded (2.91 m/s, run 0134) -- so it fired on estimator spikes, not "
                        "on overspeed. One accepted PnP fix moves the estimate 0.4-1.4 m in a tick")
    g.add_argument("--v-cap-s", type=float, default=0.5,   # 0.5 = what Gollum 0185 flew (2026-09-22), the default since 2026-09-24 (0.3 through 0192)

                   help="s the speed must stay over the cap before it counts. 0 = the old "
                        "single-sample behaviour. No course run has ever spent a measurable "
                        "moment above 3 m/s, yet 0128 and 0134 both ended on this rule")
    g.add_argument("--sigma-p-max", type=float, default=0.0,
                   help="land when the position 1-sigma exceeds this; 0 = off (IMU-only sigma grows within seconds; meaningful once vision is in)")
    g.add_argument("--fence-xy", type=float, default=3.0, help="m from the pad, either axis")
    g.add_argument("--fence-up", type=float, default=3.0)
    g.add_argument("--fence-margin-m", type=float, default=3.0,   # 3 = what Gollum 0185 flew (2026-09-22), the default since 2026-09-24 (1.5 through 0192)

                   help="--law course: the fence is the path's N/E box (pad to the stop) +- this")
    g.add_argument("--fence-back-m", type=float, default=2.0,
                   help="--law course: the fence reaches this far behind the start box (south), whatever the path")
    g.add_argument("--fence-up-margin-m", type=float, default=1.0,
                   help="--law course: the ceiling is the path's highest point + this (replaces --fence-up)")
    g.add_argument("--ramp-s", type=float, default=1.5)
    g.add_argument("--takeoff-timeout-s", type=float, default=4.0)
    g.add_argument("--hover-timeout-s", type=float, default=5.0)
    g.add_argument("--touchdown-m", type=float, default=0.10)
    g.add_argument("--settle-rate", type=float, default=0.05,
                   help="end of a landing: throttle fraction per second down to idle (no motor cut)")
    g.add_argument("--land-timeout-s", type=float, default=10.0,
                   help="after the descent's nominal time plus this, settle even if the baro still reads high")
    g.add_argument("--no-override-check", action="store_true",
                   help="FC has no transmitter (feature RX_MSP): skip the override checks")
    return ap


def parse_args(argv=None, ap=None):
    ap = build_parser() if ap is None else ap
    import params
    pre, _ = ap.parse_known_args(argv)
    import drone_identity
    try:                                     # --drone, else the AIGP_DRONE parameter, else ~/.drone_name; none of them: an error naming both
        drone, drone_source = drone_identity.resolve(pre.drone, who="start_sequence")
    except drone_identity.DroneNotNamed as e:
        ap.error(str(e))
    config_used = pre.config if pre.config and os.path.exists(pre.config) else None
    # ---- the four layers, resolved HERE and not flattened into flags by a launcher.
    # 1 autonomy.yaml (`defaults:` then `drones.<name>:`), 2 the profile, 3 the
    # attempt, 4 argparse. Each is a dict.update in dest-space, and each key keeps
    # the name of the file it came from, so config_provenance says `runs/course.yaml`
    # instead of `cli` -- which is what a yaml parsed on the LAPTOP could only ever say.
    vals, camera_cfg, yaml_src = load_config(pre.config, drone)
    known = {act.dest for act in ap._actions}
    unknown = sorted(set(vals) - known)
    if unknown:
        ap.error(f"{pre.config}: unknown settings {unknown}")
    param_layers = []                        # [(label, {NAME: value}), ...] in layer order
    try:
        for k in NOT_IN_YAML:
            if k in vals:
                raise ConfigError(f"{pre.config}: {k!r} may not be set in a yaml, at any layer: "
                                  f"props-on is a typed decision every run "
                                  f"(the ROS graph: drone.launch.py ... fly:=true)")
        # layer 1 goes through the same normaliser as 2 and 3: until 2026-09-20 an
        # autonomy.yaml value was installed as a default with no type and no choices
        # check, so `law: hoverr` would have reached the flight
        vals = {k: normalise_value(ap, pre.config, k, v) for k, v in vals.items()}
        for name, resolve in ((pre.profile, profile_path), (pre.run_config, attempt_path), (pre.run_file, run_file_path)):
            if not name:
                continue
            layer, prm, label = run_layer(resolve(name), ap)
            vals.update(layer)
            yaml_src.update({k: label for k in layer})
            param_layers.append((label, prm))
    except ConfigError as e:
        ap.error(str(e))
    ap.set_defaults(**vals)
    a = ap.parse_args(argv)
    if pre.profile in _sim_profile_names() and not a.fake:
        ap.error(f"--profile {pre.profile} flies only in a simulator (aigp.registry.SIM_PROFILE_NAMES): "
                 f"it needs --fake")
    a.drone, a.config_used, a.camera_cfg = drone, config_used, camera_cfg
    a.drone_source = drone_source
    a.profile_used = None if not pre.profile else _label(profile_path(pre.profile))
    a.run_config_used = None if not pre.run_config else _label(attempt_path(pre.run_config))
    a.run_file_used = None if not pre.run_file else _label(run_file_path(pre.run_file))
    # `params:` from the profile and the attempt, layered over flight_client/params.yaml
    # under each file's own label (params.override refuses an unknown name, a value of the
    # wrong type, and -- the import-order bug that used to be silent -- a key some module has
    # already read). The spawned worker and PREFLIGHT's throwaway import get the same layers
    # from params.export() (start_sequence._worker_params), not from os.environ.
    a.run_params = {}
    for label, prm in param_layers:
        try:
            params.override(prm, label)
        except params.ParamError as e:
            ap.error(f"{label}: params: {e}")
        a.run_params.update(prm)
    # WHERE each setting came from, and what the environment was. meta.json already
    # carried the resolved values; what it never carried was their provenance, so a
    # run could not be told apart from one whose yaml said something else -- and
    # DET_V2_PIPELINE=1 was silently ignored on four flights with nothing in the
    # record but a warn line. One more key in a file that already exists.
    _typed = [t for t in (list(argv) if argv is not None else sys.argv[1:])]
    _cli = set()
    for _act in ap._actions:
        for _opt in _act.option_strings:
            if any(t == _opt or t.startswith(_opt + "=") for t in _typed):
                _cli.add(_act.dest)
    a.config_provenance = {act.dest: ("cli" if act.dest in _cli
                                      else yaml_src.get(act.dest, "default"))
                           for act in ap._actions if act.dest != "help"}
    # The switches this parser derives from its own options (--native, --gate-detector,
    # --allow-unverified, --far-gates-bearing) go into params under a `derived:` label; the
    # refusals in there are the same ones as before
    try:
        _derive_params(a, ap, params)
    except params.ParamError as e:
        ap.error(str(e))
    # EVERY parameter, its value and where it came from (the file, a run yaml, a derived
    # switch): what meta.json records. Until 2026-09-21 env_snapshot filtered the environment
    # by prefix and never held LOC_MAX_RANGE_M, the one that mattered
    a.params_provenance = params.provenance()
    a.params_snapshot = params.snapshot()

    if a.runs_dir is None:
        a.runs_dir = os.path.join(REPO, "fake_runs") if a.fake else "~/flightlogs"
    a.fence_box = None                   # --law course: (n_min, n_max, e_min, e_max, up_max), course_fence_box
    if a.walk > 0:
        if a.watch > 0:
            ap.error("--walk and --watch: one or the other (--walk is a --watch with no RC stream, no map and the corner log)")
        if a.native_log == "on":
            ap.error("--walk needs --native-log off: native/logging/topics.hpp does not declare the walk's topics")
        a.watch = a.walk               # the run's length; --bench, --dry-run and no override check follow below
        a.gate_map = False               # no map: the walk is how the map gets made
        a.camera_pitch = "file"          # the pad's pitch needs gate 1 on a known map; the solve measures the tilt instead
        a.mask_check = "skip"            # read-only means read-only: `cli` would reboot the FC through its CLI, and no mask is used
    if a.watch > 0:
        if a.gate_source == "none":
            ap.error("--watch needs a --gate-source (camera, or fake on the laptop)")
        a.bench = True                   # no pilot: engaged disarmed, as the bench run is
    if a.bench:
        a.dry_run = True                 # the throttle never leaves idle
        a.no_override_check = True       # no transmitter needed: the pilot is not part of a bench run
    return _check_args(a, ap, params)


def _derive_params(a, ap, params):
    """The parameters parse_args derives from its own options, set through params.override
    under a `derived: <option>` label (they used to be os.environ writes, read by eskf15 and
    gate_detector at import and inherited by the spawned worker)."""
    # --native: eskf15 and gate_detector read these once, at import; nothing imports either
    # before this point (params.override raises, naming the module, if something ever does)
    params.override({"ESKF15_NATIVE": a.native in ("eskf", "both"),
                     "DET_NATIVE": a.native in ("detector", "both")}, "derived: --native %s" % a.native)
    # --native-est (stage 2 of the C++ port): eskf15 reads it at import, with ESKF15_NATIVE
    params.override({"ESKF15_NATIVE_FULL": a.native_est == "on"}, "derived: --native-est %s" % a.native_est)
    # --native-det (stage 4 of the C++ port): gate_native reads it when it builds its detector class
    params.override({"DET_FRAME_NATIVE": getattr(a, "native_det", "off") == "on"},
                    "derived: --native-det %s" % getattr(a, "native_det", "off"))
    # --gate-upright: gate_detector builds the upright test (gate_upright.GATE_UPRIGHT) at import
    params.override({"DET_GATE_UPRIGHT": str(getattr(a, "gate_upright", "body"))},
                    "derived: --gate-upright %s" % getattr(a, "gate_upright", "body"))
    # --drone (or ~/.drone_name): whose calibration camera_model and yaw_plan load; they read it
    # live, so this also reaches PREFLIGHT's throwaway import and the spawned worker
    if a.drone:
        params.override({"AIGP_DRONE": str(a.drone)}, "derived: --drone %s" % a.drone)
    # --gate-detector: every mode but classical runs v2 somewhere, so it needs the
    # corner path built at the import; the mode itself reaches gate_hold.GateMeasurement
    # (the single gate) and gate_detector.observe_all (the map run's every-blob path)
    # in the detector's worker (vision_proc, spawned) through GATE_DETECTOR_MODE
    # an old spelling of a mode (--gate-detector hybrid-merge, V1pV2's name before
    # 2026-09-20) is canonicalised HERE, once, so the run log, PREFLIGHT's line and the
    # worker's parameters all name the mode the way gate_hold.GATE_DETECTOR_MODES does
    from aigp.registry import DETECTOR_MODE_ALIASES
    a.gate_detector = DETECTOR_MODE_ALIASES.get(a.gate_detector, a.gate_detector)
    # A named preset (flight_client/detector_presets.py: V3 = V1pV2 + the candidate's parameters):
    # the worker runs its BASE mode, and the preset's values go in as params.setdefault, so any
    # explicit layer (a run yaml's `params:`) beats them and the record names it. a.gate_detector
    # stays the preset's name (the run log, PREFLIGHT, meta.json); a.gate_detector_mode is the mode.
    import detector_presets
    a.gate_detector_mode = detector_presets.base_mode(a.gate_detector)
    if a.gate_detector in detector_presets.PRESETS:
        why = detector_presets.requirement_error(a.gate_detector, a)
        if why:
            ap.error(why)
        if a.gate_source == "camera" and a.native not in ("detector", "both"):
            ap.error("--gate-detector %s needs the C++ v2 detector with the camera (--native detector or "
                     "both; have --native %s): its chroma segmentation (DET_V3_SEG_CHROMA) exists only in "
                     "C++, and the Python v2 would fly without it, silently" % (a.gate_detector, a.native))
        params.setdefault(detector_presets.preset_params(a.gate_detector), detector_presets.label(a.gate_detector))
    v2_mode = a.gate_detector_mode != "classical"
    params.override({"DET_CORNERS_V2": v2_mode,
                     "DET_V2_NATIVE": v2_mode and a.native in ("detector", "both"),
                     "GATE_DETECTOR_MODE": a.gate_detector_mode},
                    "derived: --gate-detector %s" % a.gate_detector)
    # DET_VERIFIED_ONLY, the publish gate (gate_detector._observation_verified), written
    # HERE rather than left to whatever the board's environment happens to hold.
    #
    # It was not set anywhere -- not in onboard/, not in a run profile, not autonomy.yaml --
    # so it lived entirely on gate_detector's module default, and the tree the board
    # actually flew on 2026-09-19 did not contain the two lines that apply it at all. The
    # logs prove it: 10.62 sightings a frame on 0123 against the 1.77 a faithful replay
    # emits with the gate on (board_vs_checkout.md 3.4). Nothing said so on the console,
    # because there was nothing to say it.
    #
    # Now: a v2 mode exports it explicitly, and turning it OFF needs --allow-unverified.
    # gate_detector reads it at import and the detector's worker is spawned, so this
    # assignment -- before any import of it -- is what the worker gets.
    _verified_off = not params.get("DET_VERIFIED_ONLY", live=True)
    if v2_mode and _verified_off and not a.allow_unverified:
        ap.error("DET_VERIFIED_ONLY false (%s) with --gate-detector %s: the publish gate is what keeps "
                 "v2's rejects and its pose-less fragments out of map_fusion. Flying without it "
                 "is what the 2026-09-19 night did by accident (10.6 sightings a frame, "
                 "MapFusion.offer 24-41 %% of wall time under the estimator lock). Pass "
                 "--allow-unverified to mean it."
                 % (params.provenance().get("DET_VERIFIED_ONLY", params.FILE_SOURCE), a.gate_detector))
    params.override({"DET_VERIFIED_ONLY": not (v2_mode and a.allow_unverified)},
                    "derived: --allow-unverified" if a.allow_unverified else "derived: the publish gate")
    # --gate-map used to REFUSE every non-classical mode with the native detector, because
    # the native class overrode observe_all with the C++ classical cascade and so never
    # reached v2. It now overrides only the classical STAGE
    # (gate_native._observe_all_classical) and inherits the mode dispatch, so the map path
    # runs the same four modes as the single gate, in C++ or in Python. The refusal that
    # stood here (and came back in origin/main at 82f8f60, written before the fix) is gone;
    # PREFLIGHT's `native modules` check asserts the invariant it guarded instead.
    #
    # --far-gates-bearing: gate_detector reads DET_V2_FAR_BEARING at import for its half of
    # the flag, and gate_v2_native passes it into the C++ SpeedConfig for the other half, so
    # it has to be set here beside the other DET_* variables. Meaningless without v2, so it
    # is only exported in a v2 mode -- and refused with --gate-detector classical rather
    # than silently ignored.
    if a.far_gates_bearing and not v2_mode:
        ap.error("--far-gates-bearing needs a v2 --gate-detector mode (v2, hybrid-v2-first, "
                 "hybrid-v1-first or V1pV2): the classical path has no far-gate prune to undo")
    params.override({"DET_V2_FAR_BEARING": bool(v2_mode and a.far_gates_bearing)},
                    "derived: --far-gates-bearing" if a.far_gates_bearing else "derived: no --far-gates-bearing")


# --gate-map-preset gpn: GPN's fusion as scored (each option given explicitly still wins; None = not given)
GPN_FUSION = dict(gate_map_partial=True, gate_map_partial_map_sigma=0.055, gate_map_alias_consider=True,
                  gate_map_stack_kind_assoc=True, gate_map_point="mid", gate_map_main_sigma_hv="measured",
                  gate_map_floors="measured", gate_map_row_cov=True, gate_map_near_field_m=2.0, gate_map_capture_epochs=True,
                  gate_map_oosm_s=0.15)
# the options' own defaults (what flew) when neither given nor preset
FUSION_DEFAULTS = dict(gate_map_partial=False, gate_map_alias_consider=False, gate_map_stack_kind_assoc=False,
                       gate_map_point="as_is", gate_map_main_sigma_hv="off", gate_map_floors="off", gate_map_row_cov=False,
                       gate_map_near_field_m=0.0, gate_map_capture_epochs=False, gate_map_oosm_s=0.0)


def parse_sigma_hv(text):
    """--gate-map-sigma-hv / --gate-map-main-sigma-hv: None or 'off' (the isotropic term), 'measured'
    (map_fusion.MAP_SIGMA_HV_MEASURED) or 'H,V' m (both > 0)."""
    if text is None or str(text).strip() == "off":
        return None
    if str(text).strip() == "measured":
        import map_fusion
        return tuple(map_fusion.MAP_SIGMA_HV_MEASURED)
    parts = [p for p in str(text).split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"{text!r}: 'H,V' in m or 'measured'")
    h, v = float(parts[0]), float(parts[1])
    if not (h > 0 and v > 0):
        raise ValueError(f"{text!r}: both sigmas must be positive")
    return h, v


def _course_args(a, ap):
    # ONE COURSE (seqlib/course.py, 2026-12-06): the fusion's map and guidance's spline are the course's own unless named, and a
    # named one must be the course's by sha256 (a new map named alone flew the estimator on it and guidance on PQ1's)
    _prov = getattr(a, "config_provenance", {})
    try:
        a.course_def = course_mod.load(a.course)
        _fmap, _fval = course_mod.resolve_map(a.course_def, a.gate_map_file, _prov.get("gate_map_file", "default") != "default")
        _kpath, _kval = course_mod.resolve_knots(a.course_def, a.course_knots, _prov.get("course_knots", "default") != "default")
    except course_mod.CourseError as e:
        ap.error(f"--course {a.course}: {e}")
    if _fval != a.gate_map_file:
        a.gate_map_file = _fval
        a.config_provenance["gate_map_file"] = f"derived: course {a.course}"
    if _kval != a.course_knots:
        a.course_knots = _kval
        a.config_provenance["course_knots"] = f"derived: course {a.course}"
    a.course_files = dict(map=course_mod.own_map(a.course_def), fusion_map=_fmap, knots=_kpath)


def _gpn_fusion_args(a, ap):
    """GPN's fusion switches resolved (preset, then the defaults) and checked; the parsed map terms as
    gate_map_main_sigma_hv_v / gate_map_sigma_hv_v; the partial rows' MapFusion settings as gate_map_partial_kw (seqlib.map_noise)."""
    preset = getattr(a, "gate_map_preset", "none")
    for k, v in FUSION_DEFAULTS.items():               # gate_map_partial first: the partial-row switches follow it
        if getattr(a, k, None) is None:
            gpn = preset == "gpn" and not (k in ("gate_map_alias_consider", "gate_map_stack_kind_assoc") and not a.gate_map_partial)
            gpn = gpn and not (k == "gate_map_oosm_s" and not a.gate_map_capture_epochs)    # the window is per capture epoch
            val = GPN_FUSION[k] if gpn else v
            setattr(a, k, val)
            if hasattr(a, "config_provenance") and gpn:
                a.config_provenance[k] = "derived: --gate-map-preset gpn"
    if preset == "gpn" and a.gate_map_partial_map_sigma is None and a.gate_map_partial:
        a.gate_map_partial_map_sigma = GPN_FUSION["gate_map_partial_map_sigma"]
    if a.gate_map_near_field_m < 0:
        ap.error(f"--gate-map-near-field-m {a.gate_map_near_field_m:g}: 0 (off) or a distance")
    if a.gate_map_oosm_s < 0:
        ap.error(f"--gate-map-oosm-s {a.gate_map_oosm_s:g}: 0 (off) or a window in s")
    if a.gate_map_oosm_s and not a.gate_map_capture_epochs:
        ap.error("--gate-map-oosm-s needs --gate-map-capture-epochs (out-of-sequence fusion is per capture epoch)")
    try:
        a.gate_map_main_sigma_hv_v = parse_sigma_hv(a.gate_map_main_sigma_hv)
    except ValueError as e:
        ap.error(f"--gate-map-main-sigma-hv: {e}")
    sig = a.gate_map_sigma_hv
    if sig is None and a.gate_map_partial:
        sig = "measured"                                  # not typed: the partial rows' measured map term
    if sig is not None and str(sig).strip() != "off" and not a.gate_map_partial:
        ap.error("--gate-map-sigma-hv is the partial updates' map term: it needs --gate-map-partial")
    try:
        a.gate_map_sigma_hv_v = parse_sigma_hv(sig)
    except ValueError as e:
        ap.error(f"--gate-map-sigma-hv: {e}")
    if a.gate_map_states and a.gate_map_main_sigma_hv_v is None:
        ap.error("--gate-map-states needs --gate-map-main-sigma-hv (the states' prior)")
    if a.gate_map_states and a.gate_map_view_corr:
        ap.error("--gate-map-states and --gate-map-view-corr: not together")
    if a.gate_map_floors != "measured" and a.gate_map_bearing_floor != "fixed":
        ap.error("--gate-map-bearing-floor is for --gate-map-floors measured")
    import map_fusion
    try:
        gs = map_fusion.load_map(a.gate_map_file)
    except (OSError, ValueError, KeyError) as e:
        ap.error(f"--gate-map-file {a.gate_map_file}: does not load: {e}")
    if [str(g["label"]) for g in gs] != [str(x) for x in a.course_def["openings"]]:
        ap.error(f"--gate-map-file {a.gate_map_file}: openings {[str(g['label']) for g in gs]}, course {a.course} has "
                 f"{a.course_def['openings']}")
    # the partial rows' settings (map_fusion.MapFusion's keyword arguments; off: not passed at all)
    kw = {}
    others = dict(alias_consider=a.gate_map_alias_consider, stack_kind_assoc=a.gate_map_stack_kind_assoc,
                  partial_map_sigma=a.gate_map_partial_map_sigma is not None, stack_margin=a.gate_map_stack_margin is not None,
                  partial_tau=a.gate_map_partial_tau is not None,
                  partial_corr=str(a.gate_map_partial_corr or "off").strip().lower() != "off",
                  partial_corr_consider=a.gate_map_partial_corr_consider,
                  partial_corr_map=a.gate_map_partial_corr_map is not None)
    if a.gate_map_partial:
        kw["partial"] = True
        if a.gate_map_alias_consider:
            kw["alias_consider"] = True
        if a.gate_map_stack_kind_assoc:
            kw["stack_kind_assoc"] = True
        if a.gate_map_partial_map_sigma is not None:
            kw["partial_map_sigma"] = float(a.gate_map_partial_map_sigma)
        if a.gate_map_stack_margin is not None:
            kw["stack_margin"] = float(a.gate_map_stack_margin)
        if a.gate_map_partial_tau is not None:
            kw["partial_tau_s"] = float(a.gate_map_partial_tau)
        if a.gate_map_sigma_hv_v is not None:
            kw["map_sigma_hv"] = tuple(a.gate_map_sigma_hv_v)
        corr = a.gate_map_partial_corr
        if corr is None and a.gate_map_partial_tau is None:
            corr = PARTIAL_CORR_DEFAULT
        if corr is not None and str(corr).strip().lower() != "off":
            try:
                tau, eta = (float(x) for x in str(corr).split(","))
            except ValueError:
                ap.error("--gate-map-partial-corr TAU,ETA: two numbers (or off)")
            if a.gate_map_partial_tau is not None:
                ap.error("--gate-map-partial-corr: not with --gate-map-partial-tau")
            if not (tau > 0 and 0.0 <= eta < 1.0):
                ap.error("--gate-map-partial-corr TAU,ETA: TAU > 0, 0 <= ETA < 1")
            kw["partial_corr_tau_s"], kw["partial_corr_eta"] = tau, eta
            if a.gate_map_partial_corr_consider:
                kw["partial_corr_consider"] = True
            cmap = a.gate_map_partial_corr_map or PARTIAL_CORR_MAP_DEFAULT
            if cmap != "iso":
                kw["partial_corr_map"] = cmap
        elif a.gate_map_partial_corr_consider or a.gate_map_partial_corr_map is not None:
            ap.error("--gate-map-partial-corr-consider / -corr-map need the bias states (not --gate-map-partial-corr off)")
        if a.gate_map_states and "partial_corr_tau_s" not in kw:
            ap.error("--gate-map-states with --gate-map-partial needs the bias states (--gate-map-partial-corr)")
    elif any(others.values()):
        ap.error("--gate-map-%s needs --gate-map-partial" % next(k for k, v in others.items() if v).replace("_", "-"))
    a.gate_map_partial_kw = kw


# --gate-map-partial's correlated-error states (map_fusion partial_corr_tau_s / _eta, eskf15.ColoredBias; gsc-corrfus 2026-10-29):
# tau 0.454 s, eta 0.25 from the averaging-curve fit of whitened partial-row residuals on real flights NOT 0185 (r_close
# calibration rows, gollum 0135, frodo 0200; tools/amodal_corners/gsc/corrfus/cf_corr.py), on by default with --gate-map-partial
PARTIAL_CORR_DEFAULT = "0.454,0.25"
# --gate-map-partial-corr-map not typed: "iso" (gsc-corrfus + gsc-integrate as merged; "white" / "bias" replayed and not adopted)
PARTIAL_CORR_MAP_DEFAULT = "iso"


def _check_args(a, ap, params):
    """The rest of parse_args: the refusals and the derived fields (unchanged 2026-09-21; only
    the LOC_MAX_RANGE_M ceiling now reads the parameter instead of the environment)."""
    # nobody measured it on this drone: unset, or only autonomy.yaml's `defaults:` value (PREFLIGHT refuses to fly on it)
    a.hover_throttle_is_guess = a.hover_throttle is None or a.config_provenance["hover_throttle"] == "yaml:defaults"
    if a.hover_throttle is None:
        a.hover_throttle = a.hover_throttle_guess
    # --alt-omega: the altitude gains as physics, scaled to this airframe's hover throttle
    # through the thrust map (both laws use a.alt_kp/kd; the hover law a.alt_ki too)
    a.alt_gains_derived = a.alt_omega > 0.0
    if a.alt_gains_derived:
        import hover_controller
        for _d in ("alt_kp", "alt_kd", "alt_ki"):
            a.config_provenance[_d] = f"derived: alt_gains_from(omega {a.alt_omega:g}, zeta {a.alt_zeta:g})"
        a.alt_kp, a.alt_kd, a.alt_ki = hover_controller.alt_gains_from(a.alt_omega, a.alt_zeta, a.hover_throttle,
                                                                       a.thrust_map_exp)
    # --control: the preset over the individual gains (every loop, both laws)
    # --control is a PRESET that rewrites other gains. It used to do so silently, so
    # a run's pos_ki read 0 with nothing saying why. Recorded as its own source.
    if a.control in ("p", "pd"):
        a.pos_ki = a.alt_ki = a.alt_ki_level = 0.0
        for _d in ("pos_ki", "alt_ki", "alt_ki_level"):
            a.config_provenance[_d] = f"--control {a.control}"
    if a.control == "p":
        a.pos_kd = a.alt_kd = a.att_kd = 0.0
        for _d in ("pos_kd", "alt_kd", "att_kd"):
            a.config_provenance[_d] = "--control p"
    if a.course_se3_ff_lead_s is None:
        a.course_se3_ff_lead_s = 0.25 if a.fc_mode == "angle" else 0.05
    if a.liftoff_throttle is None:
        a.liftoff_throttle = 0.9 * a.hover_throttle
        a.config_provenance["liftoff_throttle"] = "derived: 0.9 x hover_throttle"
    if not (0.0 < a.idle_throttle < a.liftoff_throttle <= a.hover_throttle <= a.max_throttle <= 1.0):
        ap.error("need 0 < idle < liftoff <= hover (or the guess) <= max throttle <= 1")
    signs = a.stick_signs if isinstance(a.stick_signs, (list, tuple)) else str(a.stick_signs).split(",")
    a.stick_signs = tuple(float(x) for x in signs)
    if len(a.stick_signs) not in (2, 3):
        ap.error("--stick-signs takes roll,pitch[,yaw]")
    if len(a.stick_signs) == 2:
        a.stick_signs = (*a.stick_signs, 1.0)
    if a.gate_fake_partial and a.gate_source != "fake":
        ap.error("--gate-fake-partial is for --gate-source fake")
    if a.fake_vision_drop is not None and not (a.fake and a.gate_source == "fake" and a.gate_map):
        ap.error("--fake-vision-drop is for --fake --gate-source fake --gate-map")
    if a.fake_course_raise_s > 0 and not a.fake:
        ap.error("--fake-course-raise-s is for --fake")
    if a.native_cuda == "require" and (a.native not in ("detector", "both") or a.gate_detector == "classical"):
        ap.error(f"--native-cuda require needs --native detector/both and a v2 --gate-detector mode (have native "
                 f"{a.native}, detector {a.gate_detector}): only the C++ v2 module has a CUDA dense stage")
    if a.gate_map_pose_cov:
        # PREFLIGHT, on the pad: the measured covariance needs the map fusion and a noise file that loads (an unknown model raises)
        if not a.gate_map:
            ap.error("--gate-map-pose-cov weights the map fusion's fixes: it needs --gate-map")
        from seqlib.map_noise import pose_cov_noise_path
        try:
            import pose_uncertainty
            kinds = pose_uncertainty.load_noise_file(pose_cov_noise_path(a))
        except (OSError, ValueError, TypeError) as e:
            ap.error(f"--gate-map-pose-cov: the noise file {a.gate_map_cov_noise} does not load: {e}")
        if not ({"classical", "v2"} & set(kinds)):
            ap.error(f"--gate-map-pose-cov: {a.gate_map_cov_noise} has no model for the classical or the v2 corners (has {sorted(kinds)})")
        if a.gate_map_cov_scale <= 0 or a.gate_map_cov_floor_m < 0 or a.gate_map_cov_map_sigma < 0 or a.gate_map_cov_normal_floor_deg <= 0:
            ap.error("--gate-map-cov-scale and --gate-map-cov-normal-floor-deg must be positive, the floors not negative")
    if a.gate_map_view_corr and a.gate_map_tau_c <= 0:
        ap.error(f"--gate-map-view-corr acts within --gate-map-tau-c, which is {a.gate_map_tau_c:g} (off)")
    # --gate-map-view-rho / -cross / -pp / -partial without --gate-map-view-corr: not refused, and not used (map_noise passes them
    # only with it): runs/course.yaml carries the model for the runs on it that turn the correlation on, and a run file may turn it
    # off (runs/planned/manual.yaml); the bundle records view_corr false and no model
    if a.gate_map_view_rho is not None:
        try:
            vr = [float(x) for x in str(a.gate_map_view_rho).split(",")]
        except ValueError:
            vr = []
        if len(vr) not in (3, 4):
            ap.error(f"--gate-map-view-rho {a.gate_map_view_rho!r}: PEAK,DEG,LNR[,FLOOR]")
        fl = vr[3] if len(vr) == 4 else 0.0
        if not (0.0 <= vr[0] <= 1.0 and vr[1] > 0.0 and vr[2] > 0.0 and 0.0 <= fl <= vr[0]):
            ap.error(f"--gate-map-view-rho {a.gate_map_view_rho}: PEAK in [0, 1], DEG and LNR > 0, FLOOR in [0, PEAK]")
    for k_ in ("cross", "pp"):
        v_ = getattr(a, "gate_map_view_rho_" + k_)
        if v_ is not None and not (0.0 <= v_ <= 1.0):
            ap.error(f"--gate-map-view-rho-{k_} {v_:g}: in [0, 1]")
    if a.gate_map_view_rho_partial is not None and a.gate_map_view_rho_partial > 1.0:
        ap.error(f"--gate-map-view-rho-partial {a.gate_map_view_rho_partial:g}: in [0, 1], or < 0 for the view model")
    _course_args(a, ap)                  # before the map loads below: the course decides which map and spline (seqlib/course.py)
    _gpn_fusion_args(a, ap)
    if a.gate_detector == "learned" and not (a.gate_map and a.native in ("detector", "both")):
        ap.error(f"--gate-detector learned is a --gate-map detector on the C++ v2 module (its pose is v2's step 4 "
                 f"in C++): it needs --gate-map and --native detector/both (have gate_map {a.gate_map}, "
                 f"--native {a.native})")
    if getattr(a, "native_det", "off") == "on" and (a.native not in ("detector", "both")
                                                    or a.gate_detector == "classical"):
        ap.error(f"--native-det on is the detector's orchestration in C++ on top of --native detector/both and "
                 f"a v2 --gate-detector mode (have --native {a.native}, --gate-detector {a.gate_detector})")
    if a.native_est == "on" and a.native not in ("eskf", "both"):
        ap.error(f"--native-est on is the C++ estimator's next steps on top of --native eskf/both (have --native {a.native})")
    if a.cells < 0 or a.cells > 12:
        ap.error(f"--cells {a.cells}: 0 (infer) or the pack's count, 1-12")
    if a.course_lost_land_s < 0 or (0 < a.course_lost_land_s < 3.0):
        ap.error(f"--course-lost-land-s {a.course_lost_land_s:g}: 0 (off) or at least 3 s -- clean course runs' "
                 "longest silences were 2.0-3.3 s")
    if a.pad_pitch_mount_deg is None:
        # the mount the flop check is measured about: the planned tilt when the run names one (2026-11-22: course.yaml's
        # camera_tilt_planned_deg 25 with the old default 0 refused every start of a camera really mounted 25 up)
        if a.camera_tilt_planned_deg is not None:
            a.pad_pitch_mount_deg = float(a.camera_tilt_planned_deg)
            a.config_provenance["pad_pitch_mount_deg"] = f"derived: camera_tilt_planned_deg {a.camera_tilt_planned_deg:g}"
        else:
            a.pad_pitch_mount_deg = 0.0
    if a.camera_tilt_planned_deg is not None:
        # the run names the camera tilt its heading table was planned for: pick the table, or check the one named
        from seqlib import tilt_tables
        if a.pad_tilt_tol_deg <= 0:
            ap.error(f"--pad-tilt-tol-deg {a.pad_tilt_tol_deg:g}: more than 0 deg")
        _se3 = a.law == "course" and a.course_law == "se3"
        try:
            _planned, _table = tilt_tables.resolve(a.camera_tilt_planned_deg, a.course_se3_table,
                                                   course_mod.manifest(a.course_def))      # the course's own tables
        except (tilt_tables.TiltTableError, course_mod.CourseError) as e:
            ap.error(f"--camera-tilt-planned-deg: {e}")
        if _se3 and not a.course_se3_table:
            a.course_se3_table = _table
            a.config_provenance["course_se3_table"] = f"derived: camera_tilt_planned_deg {_planned:g}"
        # the detectors' mount tilt is a setting of its own: as resolved, every layer applied (live: nothing is bound to it here). Within the
        # pad's tolerance, not equal: a mount measured at 1.3 deg flies the 0 deg table. Not set: the calibration's tilt, judged on the pad
        _mount = params.get("DET_CAMERA_TILT_DEG", live=True)
        if _mount is not None and abs(_mount - _planned) > a.pad_tilt_tol_deg:
            ap.error(f"params: DET_CAMERA_TILT_DEG {_mount:g} ({params.provenance().get('DET_CAMERA_TILT_DEG')}) and camera_tilt_planned_deg "
                     f"{_planned:g} ({a.config_provenance.get('camera_tilt_planned_deg')}): the detectors would be told a camera {abs(_mount - _planned):g} "
                     f"deg from the one the heading table was planned for (--pad-tilt-tol-deg {a.pad_tilt_tol_deg:g}); set both to the mount")
    if a.course_se3_heading != "table":
        if getattr(a, "course_se3_allow_inverted", False):
            ap.error(f"--course-se3-allow-inverted requires --course-se3-heading table (got {a.course_se3_heading!r}; "
                     "28-column quaternion tables carry their own heading)")
        # the heading the table flies (tilt_tables.with_heading): its face-gate twin, by file
        from seqlib import tilt_tables
        if not (a.law == "course" and a.course_law == "se3"):
            ap.error(f"--course-se3-heading {a.course_se3_heading}: a heading of the se3 table (--law course --course-law se3)")
        try:
            _named = a.course_se3_table
            a.course_se3_table = tilt_tables.with_heading(_named, a.course_se3_heading, course_mod.manifest(a.course_def))
        except (tilt_tables.TiltTableError, course_mod.CourseError) as e:
            ap.error(f"--course-se3-heading: {e}")
        a.config_provenance["course_se3_table"] = (f"derived: course_se3_heading {a.course_se3_heading} of "
                                                   f"{a.config_provenance.get('course_se3_table', 'default')} table {_named}")
    if a.course_se3_table:
        # relative: the repository's, as course.check_table hashes it; never the current directory's (the file checked is the file flown)
        a.course_se3_table = os.path.join(REPO, os.path.expanduser(a.course_se3_table))
    if a.course_law == "se3":
        # flies off the simulator since 2026-11-20 (owner: "remove that guard"; se3 is tested at the competition)
        if not a.course_se3_table or not os.path.isfile(os.path.expanduser(a.course_se3_table)):
            ap.error(f"--course-law se3 needs --course-se3-table, the file gen_traj wrote (have {a.course_se3_table!r})")
        try:                             # the table is the course's, planned on its map and on the spline flown (seqlib/course.py)
            a.course_files["table_sha256"] = course_mod.check_table(a.course_def, a.course_se3_table, a.course_files["knots"])
        except course_mod.CourseError as e:
            ap.error(f"--course {a.course}: {e}")
        if a.course_lost == "hold":
            ap.error("--course-lost hold resumes the pq1 path follower; it is not wired for --course-law se3")
        # Table/flag pairing for full-attitude (28-col) inverted tables vs 20-col upright tables:
        _tab_path = os.path.expanduser(a.course_se3_table)
        with open(_tab_path, encoding="utf-8") as _tf:
            _hdr = [c.strip() for c in _tf.readline().split(",")]
        _has_att = "qw" in _hdr and len(_hdr) >= 28
        if a.course_se3_allow_inverted:
            if not _has_att:
                ap.error("--course-se3-allow-inverted requires a 28-column full-attitude table (qw..c_ref); "
                         "a 20-column table has no yaw reference under parallel-transport flatness")
            if getattr(a, "att_source", "eskf") == "fc":
                ap.error("--course-se3-allow-inverted cannot fly with --att-source fc (Euler roll/pitch breaks when inverted; use --att-source eskf)")
            if a.course_se3_heading != "table":
                ap.error(f"--course-se3-allow-inverted requires --course-se3-heading table (got {a.course_se3_heading!r}; "
                         "28-column quaternion tables carry their own heading)")
        elif _has_att:
            ap.error(f"{os.path.basename(_tab_path)} is a 28-column full-attitude (Split-S) table and requires "
                     "--course-se3-allow-inverted (without it, upright tilt clamping pulls away from inverted references)")
        # the speed guard from the table's own plan (columns vn, ve, vd)
        vel = np.loadtxt(_tab_path, delimiter=",", skiprows=1, usecols=(5, 6, 7))
        a.v_cap = max(a.v_cap, a.course_se3_v_cap_factor * float(np.max(np.linalg.norm(vel, axis=1))))
    if a.course_lost == "hold":
        if a.course_lost_after_s < 1.0:
            ap.error(f"--course-lost-after-s {a.course_lost_after_s:g}: under 1 s a normal gap between fixes "
                     "(2.0-3.3 s on clean runs) would hold the course every few seconds")
        if a.course_lost_max_s <= a.course_lost_after_s:
            ap.error(f"--course-lost-max-s {a.course_lost_max_s:g} must exceed --course-lost-after-s "
                     f"{a.course_lost_after_s:g}, or the hold lands the instant it begins")
        if a.course_lost_yaw_dps <= 0 or a.course_lost_yaw_span_deg < 0 or a.course_lost_resume_k < 1:
            ap.error("--course-lost hold needs --course-lost-yaw-dps > 0, --course-lost-yaw-span-deg >= 0 "
                     "and --course-lost-resume-k >= 1")
    if a.camera_pitch is None:
        a.camera_pitch = "pad" if a.gate_source == "camera" else "file"
    if a.pad_camera_height is None:
        import camera_model
        a.pad_camera_height = camera_model.PAD_CAMERA_HEIGHT_M
    if a.walk > 0:
        # every distance and orientation in the map comes through this file: no fallback is acceptable here, where the
        # flight's own loader would go on with the sim pinhole (no file) or Bilbo's (no drone named), and say so only in a warning
        import camera_model
        src = camera_model.CALIB_SOURCE
        if src is None:
            ap.error(f"--walk: no usable camera calibration for {a.drone} ({camera_model.DET_CALIB_JSON}): calibrate this drone's "
                     "camera first (calibration/README.md row 8); the walk will not measure through the sim pinhole")
        if os.path.basename(os.path.dirname(os.path.abspath(src))) != a.drone:
            ap.error(f"--walk: the calibration in force is {src}, not {a.drone}'s own")
        if not camera_model.DIST_ACTIVE:
            ap.error(f"--walk: {src} has no lens distortion: not a real camera's calibration")
    if a.gate_source != "none" and not a.gate_map:
        # the pad's distance decides what the camera can latch on from the floor (METHOD 6.6 item 4)
        if a.gate_latch_partial:
            if a.gate_range_m < 2.2:
                ap.error(f"--gate-range-m {a.gate_range_m:.1f}: from the floor that close the members' inner edges "
                         "are under 150 px and even the partial fit has nothing (2.5 m is the pad asked for)")
        elif a.gate_source == "camera" and a.gate_range_m < PAD_SQUARE_MIN_M:
            ap.error(f"--gate-range-m {a.gate_range_m:.1f}: from a pad under {PAD_SQUARE_MIN_M:.1f} m the camera sees no "
                     "whole square, so the landmark would never latch and the sequence would land on the pad; "
                     "add --gate-latch-partial (the members and the bottom edge as lines, METHOD 6.6 item 4)")
        elif a.gate_range_m < 2.5:
            ap.error("--gate-range-m under 2.5: no square of the gate fits the frame that close (METHOD 6.6)")
    if a.gate_source == "camera" and a.fake and not a.fake_camera_real:
        ap.error("--gate-source camera needs the board's camera; use --gate-source fake with --fake, "
                 "or --fake-camera-real on a board to run the real camera against the fake FC")
    if a.law == "course" and a.gate_map and a.gate_source != "none" and a.gate_lost_s > 0:
        # A BLIND START (2026-10-14): the camera tilted up 25 deg (the racing line) sees no whole
        # opening from a level hover at gate height -- the picture's bottom edge is +1.2 deg, gate
        # 1's inner bottom corners -5.5 -- so the fusion's lost timer, counting from the pad's last
        # fix, lands the drone in TAKEOFF or HOVER (rung 2: 5.6 s into TAKEOFF at --gate-lost-s 3).
        # Refused here, on the pad, with the height that keeps an opening in frame, rather than in
        # the air. Every mount flown (-2.2..+3.4 deg) sees gate 1 the whole way up: blind 0 s.
        # 2026-11-21: "in frame" is what the run's detector can range-fit (geometry.blind_rule): on a
        # v2 camera run (V3) the 2+2 top strip counts -- V3 ranged gate 1 from it through Gazebo's
        # whole 25 deg takeoff and hover at 1.39 m -- the whole opening elsewhere (the corner camera).
        # With GSC on (ml_gsc, the default; v3_gsc) one side of the ring counts (geometry.gsc_findable): the
        # start needs a detection the fusion accepts, and GSC found gate 1 from its top bar alone (Gazebo, 25 deg).
        from seqlib.geometry import blind_start
        _blind, _look, _what = blind_start(a)
        if _blind > a.gate_lost_s:
            ap.error(f"the start is blind for {_blind:.1f} s, past --gate-lost-s {a.gate_lost_s:g}: no map opening "
                     f"the run's detectors can find is in the picture above {_look:.2f} m of climb ({_what}), so the lost timer would land "
                     f"the drone in TAKEOFF or HOVER. Hover at or under {_look:.2f} m (--hover-alt), or a camera "
                     f"mount that sees gate 1 from the hover")
    if getattr(a, "sim_drag", None) and not a.fake:
        ap.error("--sim-drag is the simulator's plant (--fake) only")
    if not a.pad_max_range_m > 0.0:
        ap.error(f"--pad-max-range-m {a.pad_max_range_m:g}: a range in m, above 0")
    if a.pad_max_reproj_px is not None and not a.pad_max_reproj_px > 0.0:
        ap.error(f"--pad-max-reproj-px {a.pad_max_reproj_px:g}: a bar in px, above 0")
    if a.pad_max_reproj_px is not None and a.pad_max_reproj_px > 1.0 and not a.fake:
        ap.error(f"--pad-max-reproj-px {a.pad_max_reproj_px:g}: above the classical 1.0 px only in the simulator (--fake); "
                 "a real camera's start pose keeps the bar that flew")
    if a.max_tilt_persist_s < 0.0:
        ap.error(f"--max-tilt-persist-s {a.max_tilt_persist_s:g}: a duration, 0 or more")
    if a.max_tilt_persist_s > 0.0 and not (getattr(a, "sim_lift_bounds", False) or getattr(a, "course_se3_allow_inverted", False)):
        ap.error("--max-tilt-persist-s is unflown: a simulator's racing run (--sim-lift-bounds) or inverted SE(3) (--course-se3-allow-inverted) only; every other flight "
                 "kills on one sample over --max-tilt-deg")
    if getattr(a, "sim_plant", "nominal") != "nominal" and not a.fake:
        ap.error("--sim-plant is the simulator's plant (--fake) only")
    if getattr(a, "sim_realism", "") not in ("", "none") and not a.fake:
        ap.error("--sim-realism is the simulator's plant (--fake) only")
    if a.face_init_gate:
        if not a.gate_map:
            ap.error("--face-init-gate needs --gate-map (the map gives the init gate's position)")
        if not a.gate_map_init_gate:
            ap.error("--face-init-gate needs --gate-map-init-gate to name a gate label")
    if a.course_gates and a.law != "course" and a.config_provenance.get("course_gates") != "default":
        # asked for, not the course's own default of 23 (which every hover run carries unused)
        ap.error(f"--course-gates {a.course_gates} is for --law course, not --law {a.law}")
    if a.law == "course":
        if a.circle_radius > 0:
            ap.error("--law course and --circle-radius: one or the other")
        if a.course_stop_after_gate and not a.course_stop_after_gate.startswith("gate_"):
            ap.error("--course-stop-after-gate takes a knot name like gate_0")
        import course_path
        try:
            _race = course_path.race_path(a.course_knots)
        except ValueError as e:
            ap.error(f"--course-knots: {e}")
        _path = course_path.CoursePath(np.array([0.0, 0.0, -a.hover_alt]), _race,
                                       course_map=(getattr(a, "course_files", None) or {}).get("map"))
        # --course-gates N: the stop knot, and the limits a longer path needs. This was
        # `--gates N` in gate_hover.sh (:253-259), which turned it into gate_(N-1) before the
        # board ever saw it -- so the log recorded gate_5 and never that six had been asked
        # for. Validated against the PATH's own gate count rather than a literal 23.
        # 2026-09-21: the default is 23 (both laps, gate 1 three times) and runs/course.yaml
        # writes it too. A gate count and a stop knot are two asks for one stop, settled by
        # the LAYER each came from (the command line over the attempt over the profile over
        # autonomy.yaml over the default: the order every other setting obeys, so
        # `-- --course-stop-after-gate gate_0` still beats the profile's 23): the higher one
        # flies and the record says so; the same layer asking twice is refused. The old rule
        # (typed gates beat a yaml knot, silently, never the reverse) is gone.
        _gates_src = a.config_provenance.get("course_gates", "default")
        _knot_src = a.config_provenance.get("course_stop_after_gate", "default")
        _beat = ""                      # ", outranking the knot ..." when the count won over one
        if a.course_gates and a.course_stop_after_gate:
            _g, _k = _layer_rank(a, _gates_src), _layer_rank(a, _knot_src)
            if _g == _k:
                ap.error(f"--course-gates {a.course_gates} ({_gates_src}) and --course-stop-after-gate "
                         f"{a.course_stop_after_gate} ({_knot_src}) from the same layer: one or the other. "
                         f"A shorter run is course_gates: N (N = 1 .. {len(_path.s_gate)}); course_gates: 0 "
                         "hands the stop to the knot")
            if _k > _g:
                a.config_provenance["course_gates"] = (
                    f"derived: 0, --course-stop-after-gate {a.course_stop_after_gate} ({_knot_src}) "
                    f"outranks course_gates {a.course_gates} ({_gates_src})")
                a.course_gates = 0
            else:
                _beat = f" ({_gates_src}), outranking the knot {a.course_stop_after_gate} ({_knot_src})"
        if a.course_gates:
            n_gates = len(_path.s_gate)
            if not 1 <= a.course_gates <= n_gates:
                ap.error(f"--course-gates {a.course_gates}: the path has {n_gates} gate passes "
                         f"(gate_0 .. gate_{n_gates - 1}, both laps with the stacked gate 9 counted "
                         f"twice), so N is 1 to {n_gates}")
            a.course_stop_after_gate = f"gate_{a.course_gates - 1}"
            a.config_provenance["course_stop_after_gate"] = f"derived: --course-gates {a.course_gates}{_beat}"
            _flight = 40.0 + 15.0 * a.course_gates
            if a.max_flight_s < _flight:
                a.max_flight_s = _flight
                a.config_provenance["max_flight_s"] = (
                    f"derived: --course-gates {a.course_gates} (40 + 15 s a gate)")
            # only if it IS a limit: --max-session-s 0 means "no limit", and a derived
            # rule must not quietly impose one on a run that asked for none
            if 0.0 < a.max_session_s < a.max_flight_s + 180.0:
                a.max_session_s = a.max_flight_s + 180.0
                a.config_provenance["max_session_s"] = (
                    f"derived: --course-gates {a.course_gates} (max_flight_s + 180 s for the arm)")
        if a.course_stop_after_gate and a.course_stop_after_gate not in _path.s_gate:
            ap.error(f"--course-stop-after-gate {a.course_stop_after_gate}: no such gate knot "
                     f"(gate_0 .. gate_{len(_path.s_gate) - 1})")
        # the fence is the path's own box, and its ceiling the path's top + --fence-up-margin-m:
        # --fence-xy and --fence-up are not used by the course (course_fence_box)
        a.fence_box = course_fence_box(a)
        a.fence_up = a.fence_box[4]
        # derived from the path, so whatever --fence-up or the yaml said is gone
        a.config_provenance["fence_up"] = "derived: course_fence_box (the path's own box)"
        if a.max_flight_s < 60.0:
            ap.error("--law course: raise --max-flight-s (two laps at 1 m/s take about 270 s)")
        # The course law's numbers, bounded where a measurement says where the edge is
        # (tools/course_sim.py on Frodo's identified plant, 2026-09-21); after the yaml layers,
        # so a run file is held to them as well as a typed flag.
        if getattr(a, "sim_lift_bounds", False) and not a.fake:
            ap.error("--sim-lift-bounds is for a simulator (--fake) only: the course bounds keep a typo off the pad")
        _ohio_checks(ap, a)
        if getattr(a, "course_speed_table", None) and not getattr(a, "sim_lift_bounds", False):
            ap.error("--course-speed-table is unflown: a simulator (--sim-lift-bounds) only")
        for _dest, (_lo, _hi) in ({} if getattr(a, "sim_lift_bounds", False) else COURSE_GAIN_BOUNDS).items():
            _v = getattr(a, _dest)
            if not _lo <= _v <= _hi:
                ap.error(f"--{_dest.replace('_', '-')} {_v:g}: outside {_lo:g} .. {_hi:g} "
                         f"({a.config_provenance.get(_dest, '?')})")
        if a.course_kx_xy > 3.0 and a.course_att_slew_dps < 25.0:
            ap.error(f"--course-kx-xy {a.course_kx_xy:g} with --course-att-slew-dps {a.course_att_slew_dps:g}: "
                     "a stiff position loop behind a slow attitude slew limit-cycles on the tilt clamp -- kx 4 at "
                     "15 deg/s left the course in 4 of 6 simulated runs (tools/course_sim.py). kx <= 3 or slew >= 25")
        # One position-gain set per course run (owner's rule, 2026-09-21): the takeoff and hover
        # fly the hover law, the rest the course law, and 0177-0180 took off on the then-argparse
        # hover gains 0.6 / 0.9 / 0.05 while the course law held other numbers -- hover error
        # 1.04-1.09 m rms against 0.10-0.35 m on the runs whose two laws agreed. Both laws' numbers
        # must be EQUAL. Since 2026-09-21 pm the argparse defaults ARE the flown set (1.2 / 2.0 /
        # 0.15 in both laws, Frodo 0192), so a default is no longer refused: a pair left alone
        # agrees, and a pair one side of which is typed is caught by the equality below.
        for _h, _c in COURSE_GAIN_PAIRS:
            _vh, _vc = getattr(a, _h), getattr(a, _c)
            _sh, _sc = a.config_provenance.get(_h, "default"), a.config_provenance.get(_c, "default")
            _flag_h, _flag_c = "--" + _h.replace("_", "-"), "--" + _c.replace("_", "-")
            if abs(_vh - _vc) > 1e-9:
                ap.error(f"--law course: {_flag_h} {_vh:g} ({_sh}) differs from {_flag_c} {_vc:g} ({_sc}). "
                         "The hover before the course flies the same position gains as the course")
    # The far-gate cutoff is never above 18 m (owner's rule, 2026-09-21): runs/course.yaml carried
    # LOC_MAX_RANGE_M 80 on every flight to 0180 and it beat the code's 20. Checked on the PARAMETER
    # after every layer is applied (a profile, an attempt file, a --param), the same trigger as
    # before: a value some layer set. (flight_client/params.yaml's own default is 20, above the
    # ceiling, and a profile that does not set it -- hover, level, circle, gate_hold -- flies 20 as
    # it did before this check existed; the exported variable that used to be the third way in is
    # refused at the top of parse_args.)
    _loc_src = params.provenance().get("LOC_MAX_RANGE_M")
    if _loc_src is not None:
        _loc_m = params.get("LOC_MAX_RANGE_M", live=True)
        if _loc_m > LOC_MAX_RANGE_CEILING_M:
            ap.error(f"LOC_MAX_RANGE_M {_loc_m:g} m is above the {LOC_MAX_RANGE_CEILING_M:g} m ceiling "
                     f"({_loc_src}): a gate fit from further than that is never a ranged fix")
    if a.gate_map:
        if a.gate_source == "none":
            ap.error("--gate-map needs a sighting source: --gate-source camera on the board, fake on the laptop")
        if a.gate_hold_m > 0:
            ap.error("--gate-map and --gate-hold-m: one or the other")
    if a.gate_hold_m > 0:
        if a.law != "hover":
            ap.error("--gate-hold-m needs --law hover")
        if a.circle_radius > 0:
            ap.error("--gate-hold-m and --circle-radius: one or the other")
        if a.gate_source == "none":
            ap.error("--gate-hold-m needs a sighting source: --gate-source camera on the board, fake on the laptop")
        if a.gate_hold_m < 1.6:
            ap.error("--gate-hold-m under 1.6: even the opening's top edge (the hold 0.25 m above the centre) "
                     "leaves the 21.4 deg upper field that close (METHOD 6.6 item 3); 1.75 m is the near hold, 5 m the target")
        if a.gate_hold_m + 1.0 > a.fence_xy:
            ap.error(f"--gate-hold-m {a.gate_hold_m:.1f} needs --fence-xy >= {a.gate_hold_m + 1.0:.1f} "
                     f"(the hold point may be that far from the pad)")
    if a.gate_transit_m > 0:
        if a.gate_hold_m <= 0:
            ap.error("--gate-transit-m needs --gate-hold-m: the transit starts from the hold")
        if a.gate_transit_mps <= 0 or a.gate_turn_dps <= 0 or a.gate_transit_mps > 1.5:
            ap.error("--gate-transit-mps (0 < v <= 1.5) and --gate-turn-dps must be positive")
        if not -180.0 <= a.gate_turn_deg <= 180.0:
            ap.error("--gate-turn-deg: within +-180")
        behind = a.gate_transit_m if a.gate_rehover_behind_m < 0 else a.gate_rehover_behind_m
        # the fence is measured from the pad: the gate is --gate-range-m out, the plan goes further
        need = a.gate_range_m + max(a.gate_transit_m, behind) + 1.0
        if need > a.fence_xy:
            ap.error(f"the transit reaches {need - 1.0:.1f} m from the pad (--gate-range-m + the point behind the gate): "
                     f"needs --fence-xy >= {need:.1f}, got {a.fence_xy:.1f}")
        if abs(a.gate_rehover_right_m) + 1.0 > a.fence_xy:
            ap.error(f"--gate-rehover-right-m {a.gate_rehover_right_m:+.1f} needs --fence-xy >= {abs(a.gate_rehover_right_m) + 1.0:.1f}")
        if abs(abs(a.gate_turn_deg) - 180.0) < 1e-6 and not 0.6 * a.gate_hold_m <= behind <= 1.6 * max(a.gate_hold_m, a.gate_range_m):
            ap.error(f"re-hovering {behind:.1f} m behind the gate, facing it, is outside the detector's range window "
                     f"{0.6 * a.gate_hold_m:.1f}-{1.6 * max(a.gate_hold_m, a.gate_range_m):.1f} m: nothing would fuse there")
    if a.fence_up < a.hover_alt + 0.1:
        ap.error(f"--fence-up {a.fence_up:g} is not above --hover-alt {a.hover_alt:g}: the ceiling rule would land "
                 f"the drone on the way up (autonomy.yaml's fence_up is {a.fence_up:g}; pass --fence-up)")
    # --hover-alt-steps: a yaml list or "a,b,..." on the command line; every step where the
    # profile can go without a rule ending the flight (the ceiling) or the floor catching it
    if a.hover_alt_steps in (None, "", [], ()):
        a.hover_alt_steps = ()
    else:
        raw = a.hover_alt_steps if isinstance(a.hover_alt_steps, (list, tuple)) else str(a.hover_alt_steps).split(",")
        try:
            a.hover_alt_steps = tuple(float(x) for x in raw)
        except ValueError:
            ap.error(f"--hover-alt-steps takes metres separated by commas, not {a.hover_alt_steps!r}")
        if a.hover_step_s <= 0:
            ap.error("--hover-step-s must be positive")
        for z in a.hover_alt_steps:
            if z <= 0.5:
                ap.error(f"--hover-alt-steps {z:g}: a step at or under 0.5 m is a landing, not a hover "
                         "(the estimate is 0.2-0.5 m off in a hover, and the loop undershoots on a descent)")
            if z >= a.fence_up - 0.1:
                ap.error(f"--hover-alt-steps {z:g} is not under --fence-up {a.fence_up:g}: the ceiling rule would "
                         "land the drone on the climb to it")
    if a.sysid_arm:
        if a.law != "hover":
            ap.error("--sysid-arm needs --law hover")
        if a.circle_radius > 0 or a.gate_hold_m > 0:
            ap.error("--sysid-arm with --circle-radius or --gate-hold-m: one or the other")
        if not 0.0 < a.sysid_step_m <= 1.0:
            ap.error(f"--sysid-step-m {a.sysid_step_m:g}: over 0 and at most 1 m")
        if a.sysid_hold_s <= 0 or a.sysid_reps < 1:
            ap.error("--sysid-hold-s must be positive and --sysid-reps at least 1")
        if a.sysid_step_m + 0.5 > a.fence_xy:
            ap.error(f"the sysid step ({a.sysid_step_m:g} m) does not fit inside --fence-xy {a.fence_xy:g} m with "
                     "0.5 m to spare for the overshoot")
        steps_s = 2.0 * a.sysid_reps * a.sysid_hold_s
        nominal = (a.ramp_s + a.hover_alt / max(a.climb_mps, 1e-3) + 2.0 * a.hover_s + steps_s
                   + a.hover_alt / max(a.descent_mps, 1e-3))
        if a.max_flight_s < nominal + 10.0:
            ap.error(f"--max-flight-s {a.max_flight_s:g} is under the sysid flight's nominal {nominal:.0f} s "
                     f"(the steps {steps_s:.0f}) plus 10: the flight-time rule would land it mid-step")
    if a.circle_radius > 0:
        if a.law != "hover":
            ap.error("--circle-radius needs --law hover")
        if a.circle_speed <= 0 or a.circle_laps <= 0:
            ap.error("--circle-speed and --circle-laps must be positive")
        if 2 * a.circle_radius + 0.5 > a.fence_xy:
            ap.error(f"the circle (diameter {2 * a.circle_radius:.1f} m) does not fit inside --fence-xy "
                     f"{a.fence_xy:.1f} m with 0.5 m to spare")
        if a.circle_speed > 1.0:
            ap.error("--circle-speed above 1 m/s: not for the first circles (raise the limit in the source)")
        circle = make_circle(a, (0.0, 0.0), 0.0)
        nominal = (a.ramp_s + a.hover_alt / max(a.climb_mps, 1e-3) + 2.0 * a.hover_s + circle.duration
                   + a.hover_alt / max(a.descent_mps, 1e-3))
        if a.max_flight_s < nominal + 10.0:
            ap.error(f"--max-flight-s {a.max_flight_s:g} is under the circle flight's nominal {nominal:.0f} s "
                     f"(climb {a.hover_alt / max(a.climb_mps, 1e-3):.0f}, hover {a.hover_s:g} twice, the lap "
                     f"{circle.duration:.0f}, descent {a.hover_alt / max(a.descent_mps, 1e-3):.0f}) plus 10: the "
                     f"flight-time rule would land it mid-lap")
        if a.gate_source != "none" and not a.gate_map:
            # the lap on the gate anchor, nominal: the gate --gate-range-m ahead of the pad with
            # its centre 1.35 m up, the lap at --hover-alt, this drone's camera (enter_circle
            # repeats it on the LATCHED gate before flying)
            ok, why, d = circle_gate_view(circle, (a.gate_range_m, 0.0), a.hover_alt - GATE_CENTRE_ABOVE_FLOOR_M,
                                          camera_field(), gate_range_window(a), GATE_OPENING_HALF_M, GATE_RING_HALF_M)
            if not ok:
                ap.error(f"the circle would lose the gate that positions the drone: {why} (nominal: the gate "
                         f"{a.gate_range_m:g} m ahead of the pad, the lap {a.hover_alt:g} m up, centre "
                         f"{a.circle_centre or a.circle_dir} of the nose). --circle-centre back keeps a gate ahead "
                         f"in frame; else a farther pad or a smaller --circle-radius")
    return a
