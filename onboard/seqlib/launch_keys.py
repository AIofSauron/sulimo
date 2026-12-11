"""launch_keys.py -- a run yaml's `launch:` section: the ROS launch's choices for a flight, in the same file as its settings.

A profile (runs/NAME.yaml, --profile) or a run config (--run-config) may carry, beside its start_sequence settings and its
`params:`, a mapping `launch:` of the ROS launch arguments that pick HOW the graph runs (the gate nodes, the process layout, the GSC
net and solver, the self-check). The launch files (ros2_ws/src/aigp_nodes/launch/aigp_launch_common.py) read it from the profile
and the run config named in args:= (or in a bundle:='s recorded argv) and record every resolved value and where it came from in
the bundle (key `launch_settings`). start_sequence.py does not fly the ROS graph: its parser (seqlib/args.py run_layer) only
checks the section, so a typo is refused at every layer.

Precedence, highest first: an argument typed on the launch's command line (`detector_mode:=v3`; a scenario's `sim.launch` keys
are typed arguments too), the run config's `launch:`, the profile's `launch:`, the launch file's own default
(detector_mode ml_gsc since 2026-11-12, again since 2026-11-23 after a few hours of v3_gsc; ml_gsc_combined true since 2026-11-12). No environment variable is read anywhere.

    launch:
      detector_mode: ml_gsc          # v3 | v3_gsc | ml_gsc | ml | v1pv2_gsc | none | "" (the graph as before: detector / gsc as given)
      ml_gsc_combined: true
      gsc_onnx: models/learned/gsc_e2l_640x384.qb_int8.onnx
      fc_dump: 2026-09-22_1_acclpf10  # the FC dump (a dump_all.txt, its folder, or a folder under onboard/fc_config/<drone>/)
      probe: true

Standard library + PyYAML only (the launch files import it with the system Python ROS uses).
"""
import os

# name -> kind: "bool" (true / false), "int", "float", "str", or a tuple of the allowed strings
LAUNCH_KEYS = {
    "detector_mode": ("", "none", "v3", "v3_gsc", "ml_gsc", "ml", "v1pv2_gsc"),
    "fc_dump": "str",
    "ml_gsc_combined": "bool",
    "detector": ("cpp", "learned"),
    "gsc": "bool",
    "net_runtime": ("trt",),
    "net_engine": "str",
    "net_topk": "int",
    "gsc_onnx": "str",
    "gsc_engine": "str",
    "gsc_cam": "str",
    "gsc_policy": ("frame", "owner"),
    "gsc_jpeg_q": "int",
    "gsc_fast_solve1": "bool",
    "gsc_fast_ncand": "int",
    "gsc_fast_preempt": "str",
    "gsc_fast_print_pre": "str",
    "gsc_fast_ref_sub": "str",
    "gsc_fast_preempt_check": "bool",
    "gsc_fast_print_check": "bool",
    "gsc_green_sms": "int",
    "cuda_graph": "bool",
    "v3_cuda": "bool",
    "v3_classical_thread": "bool",
    "probe": "bool",
    "probe_strict": "bool",
    "probe_clip": "str",
    "probe_camera_hz": "float",
    "probe_margin": "float",
    "probe_force": "bool",
    "probe_timeout_s": "float",
    "frame_deadline_ms": "float",
    "fuse_on_arrival": "bool",
    # 2026-11-20 (a run file names every launch argument: seqlib/run_file.py LAUNCH_DEFAULTS)
    "sink": ("aigplog", "rosbag2"),
    "bag_on_drone": "bool",
    "bench_replay": "str",
    "record_video": "bool",
    "ml_stats": "str",
    "det_stats": "str",
    "gsc_stats": "str",
    "gsc_dump": "str",
    "log_level": ("debug", "info", "warn", "error", "fatal"),   # 2026-12-08: every aigp node's ROS log level (run_file.LAUNCH_DEFAULTS)
    "verbose": "bool",                 # 2026-12-10: drone.launch.py's whole console (false: quiet_console.py)
}


class LaunchKeyError(ValueError):
    pass


# props-on is typed on the command line every time (seqlib/args.py NOT_IN_YAML, the same two words): the drone launch flies only with
# `fly:=true` typed, never from a yaml's `launch:` (Neel 2026-12-05: "we need to do dry runs potentially with no props running")
NOT_IN_YAML = ("fly", "dry_run")


def as_launch_value(path, key, v):
    """one `launch:` value checked against its kind -> the launch argument's string ("true" / "false" for a switch)"""
    if key in NOT_IN_YAML:
        raise LaunchKeyError(f"{path}: launch: {key!r} may not be set in a yaml, at any layer: props-on is a typed decision every run "
                             "(ros2 launch aigp_nodes drone.launch.py run:=FILE fly:=true; without it the drone launch is a dry run)")
    if key == "bench_replay":
        raise LaunchKeyError(f"{path}: launch: 'bench_replay' may not be set in a yaml, at any layer: it plays a recorded log in place of the FC "
                             "link and the camera, so it is typed each time (bench_replay:=CASE.json)")
    kind = LAUNCH_KEYS.get(key)
    if kind is None:
        near = sorted(k for k in LAUNCH_KEYS if k.split("_")[0] == str(key).split("_")[0])
        raise LaunchKeyError(f"{path}: launch: unknown key {key!r}" + (f" (near: {', '.join(near)})" if near else "")
                             + f"; the keys are {', '.join(sorted(LAUNCH_KEYS))}")
    if kind == "bool":
        if not isinstance(v, bool):
            raise LaunchKeyError(f"{path}: launch: {key} is a switch: write true or false, not {v!r}")
        return "true" if v else "false"
    if kind == "int":
        if isinstance(v, bool) or not isinstance(v, int):
            raise LaunchKeyError(f"{path}: launch: {key} is an integer, not {v!r}")
        return str(v)
    if kind == "float":
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise LaunchKeyError(f"{path}: launch: {key} is a number, not {v!r}")
        return repr(float(v))
    if v is None:
        v = ""
    if isinstance(kind, tuple):
        if v not in kind:
            raise LaunchKeyError(f"{path}: launch: {key}: {v!r} is not one of {', '.join(repr(c) for c in kind)}")
        return v
    if isinstance(v, (bool, dict, list)):
        raise LaunchKeyError(f"{path}: launch: {key} is a string (a file or a stride,top), not {v!r}")
    return str(v)


def check_section(path, section):
    """a yaml's `launch:` (None: absent) -> {key: launch-argument string}; refuses an unknown key or a bad value"""
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise LaunchKeyError(f"{path}: launch: must be a mapping of launch argument: value")
    return {str(k): as_launch_value(path, str(k), v) for k, v in section.items()}


def runs_path(name, runs_dir):
    """`course` -> <runs>/course.yaml. A bare name is looked for in runs/ ONLY (never in the current directory or the home directory:
    a stray file cannot shadow a run yaml); a name with a directory part, or an absolute path, is an explicit path taken as written
    (a leading ~ is the home directory, explicitly asked for). A RELATIVE explicit name is looked for under the repository too, last
    (`runs/detector/x.yaml`, as a detector mode's --run-config and the profiles are written), so a run resolves from ANY working
    directory and not only from the repository root; the current directory still comes first, so a path given by hand is the one taken."""
    cand = name if name.endswith((".yaml", ".yml")) else name + ".yaml"
    explicit = os.path.isabs(cand) or "/" in cand or os.sep in cand or cand.startswith("~")
    tried = (os.path.expanduser(cand), os.path.join(runs_dir, cand)) if explicit else (os.path.join(runs_dir, cand),)
    if explicit and not os.path.isabs(cand) and not cand.startswith("~"):
        tried += (os.path.join(os.path.dirname(os.path.normpath(runs_dir)), cand),)
    for p in tried:
        if os.path.exists(p):
            return os.path.abspath(p)
    raise LaunchKeyError(f"no run yaml {name!r}: looked for " + " and ".join(os.path.abspath(p) for p in tried))


def label(path, runs_dir):
    rel = os.path.relpath(os.path.abspath(path), runs_dir)
    return path if rel.startswith("..") else "runs/" + rel.replace("\\", "/")


def _opt(argv, name):
    v = None
    for i, x in enumerate(argv):
        if x == name and i + 1 < len(argv):
            v = argv[i + 1]
        elif x.startswith(name + "="):
            v = x.split("=", 1)[1]
    return v


def layers(argv, runs_dir):
    """start_sequence options -> [(label, {key: value})], lowest precedence first: the profile's `launch:`, then the run config's, then the run file's"""
    import yaml
    out = []
    for opt, what in (("--profile", "profile"), ("--run-config", "run config"), ("--run-file", "run file")):
        name = _opt(argv, opt)
        if not name:
            continue
        p = runs_path(name, runs_dir)
        with open(p, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        sec = check_section(p, cfg.get("launch") if isinstance(cfg, dict) else None)
        out.append((f"{label(p, runs_dir)} ({what})", sec))
    return out
