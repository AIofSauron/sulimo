"""run_file.py -- ONE run file fully determines a drone run (Neel, 2026-11-20: "environment variables ... did screw us the last
competition ... We want to be able to run like a JSON file or something. That'll make it very easy to see exactly what settings every
single run uses. And also to plan those runs in advance.").

    ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course.yaml              a DRY RUN (props off)
    ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course.yaml fly:=true    PROPS ON (typed, never in a yaml)

and nothing else. A run file is a yaml: the drone, the profile it builds on, any start_sequence setting (the same keys as a profile:
`--profile`, `--run-config` and `--run-file` are layers of one parser), and three sections the ROS graph reads:

    launch:       the launch arguments (seqlib/launch_keys.py LAUNCH_KEYS): detector_mode, the GSC net and solver, the self-check ...
    node_params:  every output-affecting parameter of every C++ node, node name -> {parameter: value} (NODE_PARAMS below is the full list
                  with today's values; a node whose parameter is missing from the bundle refuses to start)
    ros:          the DDS transport: domain_id, rmw (the one expected; recorded and warned about, never set: only an environment
                  variable can pick it), fastdds_profile (drone.launch.py and look.launch.py: always `local`, the graph stays on the drone)

What the run used is recorded, key for key: the bundle (tools/ros2/bundle.py) holds `run` (the file's path, sha256 and CONTENT, and the
content of the profile / run config it layered), `launch_args` (EVERY launch argument, explicit, with its source), `node_params`,
`ros`, and `overrides` (each launch argument typed on the command line, with its source); the launch writes the same, with the bundle
itself, as resolved_run.json beside the bundle, and the logger copies both into the run. `run:=<a resolved_run.json>` launches that
record again: the same bundle.

Standard library + PyYAML only (the launch files import it with the system Python ROS uses).
"""
import hashlib
import json
import os
import shlex

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RUNS_DIR = os.path.join(REPO, "runs")
SCHEMA = 1


class RunFileError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------------------------- the detector modes
# detector_mode:= -> the gate nodes, and the start_sequence options the bundle needs (option, value; value None: a bare switch).
# Until 2026-12-06 the GSC modes also forced --no-gate-map-view-corr (the C++ fusion refused view_corr beside GSC's partial rows); the
# view correlation now covers partial rows (map_fusion.cpp deweight), so the profile's / run file's gate_map_view_corr is what runs.
DETECTOR_MODES = {
    "v3": dict(detector="cpp", gsc=False, opts=(("--gate-detector", "V3"), ("--gate-map-preset", "none"))),
    "v3_gsc": dict(detector="cpp", gsc=True, opts=(("--gate-detector", "V3"), ("--gate-map-preset", "gpn"))),
    "ml_gsc": dict(detector="learned", gsc=True, opts=(("--run-config", "runs/detector/ml_main_net.yaml"),
                                                       ("--gate-detector", "learned"), ("--gate-map-preset", "gpn"))),
    # ml (Neel 2026-12-06: "yes add the ML-only mode"): the main net exactly as ml_gsc runs it (the same run config, detector, engine and
    # decode) and no GSC node: ml_vision_node alone. --gate-map-preset gpn as ml_gsc, so the fusion treats the main net's rows exactly as
    # under ml_gsc (the preset's mid point, measured floors and map term, row covariance, capture epochs and out-of-sequence window all act
    # on full rows); its partial-row switches have no rows to act on without GSC. The backup if GSC misbehaves on the Orin
    "ml": dict(detector="learned", gsc=False, opts=(("--run-config", "runs/detector/ml_main_net.yaml"),
                                                    ("--gate-detector", "learned"), ("--gate-map-preset", "gpn"))),
    # v1pv2_gsc (Neel 2026-12-06: "can we add a v1pv2 + GSC mode then, no reason not to"): V1pV2, the classical detector 0185 flew (V3 is
    # V1pV2 plus the arms of flight_client/detector_presets.py), as the primary in vision_node with GSC beside it, exactly as v3_gsc runs
    # V3 (the same GSC node, net, policy and --gate-map-preset gpn). The as-flown profile, runs/course_0185.yaml, is untouched
    "v1pv2_gsc": dict(detector="cpp", gsc=True, opts=(("--gate-detector", "V1pV2"), ("--gate-map-preset", "gpn"))),
}


def opt_value(args, name):
    """the value of start_sequence option `name` in args (the last one), or None"""
    v = None
    for i, x in enumerate(args):
        if x == name and i + 1 < len(args):
            v = args[i + 1]
        elif x.startswith(name + "="):
            v = x.split("=", 1)[1]
    return v


def with_mode_opts(args, mode, who=None):
    """args with the mode's options added (one typed that says otherwise is refused)"""
    args = list(args)
    for name, want in DETECTOR_MODES[mode]["opts"]:
        if want is None:                                # a bare switch --no-X: added, and a typed --X refused
            on = "--" + name[len("--no-"):]
            if on in args:
                raise RuntimeError(f"aigp launch: detector_mode:={who or mode} runs {name}; args:= says {on}")
            if name not in args:
                args.append(name)
            continue
        got = opt_value(args, name)
        if got is None:
            args += [name, want]
        elif got != want:
            raise RuntimeError(f"aigp launch: detector_mode:={who or mode} runs {name} {want}; args:= says {name} {got}")
    return args


def _opt_key(name, want):
    """(yaml key, the value the option forces) of a mode option: --gate-map-preset gpn -> (gate_map_preset, "gpn"); --no-X -> (X, False)"""
    if want is None:
        return name[len("--no-"):].replace("-", "_"), False
    return name[2:].replace("-", "_"), want


def _layer_cfgs(argv, runs_dir=None):
    """[(label of the layer, its yaml mapping)] of the profile / run config / run file named in argv, lowest precedence first"""
    import yaml
    out = []
    for what, label, p in layer_files(argv, runs_dir):
        with open(p, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        out.append((f"{label} ({what})", cfg if isinstance(cfg, dict) else {}))
    return out


def _params_default(name):
    """flight_client/params.yaml's default of a parameter (None: not there, or null)"""
    import yaml
    with open(os.path.join(REPO, "flight_client", "params.yaml"), encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get(name)


def check_run_file_agrees_with_mode(mode, argv, runs_dir=None):
    """RunFileError when the run file (the layer that names the run) sets an option the detector mode forces to another value. The mode's
    option is added to the command line, which outranks every yaml: a run file that says otherwise would be read as flown and not be
    (a profile may differ: the mode's option and what it replaced are recorded under `detector_mode_options`)."""
    for label, cfg in _layer_cfgs(argv, runs_dir):
        if not label.endswith("(run file)"):
            continue
        for name, want in DETECTOR_MODES[mode]["opts"]:
            if name == "--run-config":
                continue
            key, val = _opt_key(name, want)
            if key in cfg and cfg[key] != val and str(cfg[key]) != str(val):
                raise RunFileError(f"{label}: {key}: {cfg[key]!r}, but detector_mode {mode} runs {name}"
                                   + ("" if want is None else f" {want}") + f" (the mode's options outrank a yaml): write {key}: {val!r} here, "
                                   f"or pick the mode that runs {cfg[key]!r}")


def mode_record(mode, before, full, runs_dir=None):
    """What detector_mode `mode` put on the start_sequence command line, for the bundle (`detector_mode_options`): each option with the
    value it forces, whether the mode added it (`injected`) or the command line already had it, and the layers' values it replaced
    (`replaces`: the profile or run file said something else, and the mode's option won). The run config the mode layers
    (`run_config`) is listed with, for each of its `params:`, the value it replaced and where that came from.
    `before` is the options without the mode's, `full` with them."""
    cfgs = _layer_cfgs(full, runs_dir)
    opts, run_config = [], None
    src = f"detector_mode {mode} (run_file.DETECTOR_MODES)"
    for name, want in DETECTOR_MODES[mode]["opts"]:
        was_there = (("--" + name[len("--no-"):] in before or name in before) if want is None
                     else opt_value(before, name) is not None)
        if name == "--run-config":
            idx = [i for i, (lab, _) in enumerate(cfgs) if lab.endswith("(run config)")]
            if not idx:
                continue
            i = idx[0]
            lab, cfg = cfgs[i]
            lower, higher = cfgs[:i], cfgs[i + 1:]
            keys = []
            for k, v in (cfg.get("params") or {}).items():
                was, wsrc = _params_default(k), "flight_client/params.yaml (the default)"
                for llab, lcfg in lower:
                    if k in (lcfg.get("params") or {}):
                        was, wsrc = lcfg["params"][k], llab
                keys.append(dict(key=k, value=v, replaces=was, replaces_source=wsrc,
                                 outranked_by=[hl for hl, hc in higher if k in (hc.get("params") or {})]))
            top = {k: v for k, v in cfg.items() if k not in ("params", "launch")}
            run_config = dict(option=f"{name} {want}", layer=lab, injected=not was_there, options=top, params=keys, source=src)
            continue
        key, val = _opt_key(name, want)
        opts.append(dict(option=name + ("" if want is None else f" {want}"), key=key, value=val, injected=not was_there, source=src,
                         replaces=[dict(layer=lab, value=cfg[key]) for lab, cfg in cfgs if key in cfg and cfg[key] != val]))
    return dict(mode=mode, options=opts, run_config=run_config)


# --------------------------------------------------------------------------------------------------------------- the launch arguments
# EVERY launch argument with the value a launch gives it when nothing says otherwise (as the string the launch sees). This is the one
# table: tools/ros2/test_run_file.py checks it against the DeclareLaunchArgument defaults of the launch files, so a default cannot
# change in one place only. The run's record has every key of it, explicit, with its source -- nothing is left to a code default.
LAUNCH_DEFAULTS = {
    "detector_mode": "ml_gsc",          # the default detector (Neel 2026-11-23: "ML GSC not v3"; the main net and GSC run concurrently; v3_gsc stays selectable)
    "detector": "",
    "gsc": "false",
    "fc_dump": "",
    "drone": "",                        # typed: the run file flown on another drone (build_argv); empty: the file's own `drone:`
    "sink": "aigplog",
    "bag_on_drone": "false",
    "bench_replay": "",
    "record_video": "false",            # drone.launch.py only (LAUNCH_FILE_DEFAULTS: true there): the run's camera.mkv
    "probe": "false",
    "probe_strict": "false",
    "probe_clip": "",
    "probe_camera_hz": "",
    "probe_margin": "",
    "probe_force": "false",
    "probe_timeout_s": "120.0",
    "ml_gsc_combined": "true",
    "gsc_green_sms": "0",
    "net_runtime": "trt",
    "net_engine": "",
    "net_topk": "",
    "ml_stats": "",
    "det_stats": "",
    "v3_cuda": "true",
    "v3_classical_thread": "true",
    "frame_deadline_ms": "33.3",
    "fuse_on_arrival": "true",
    "gsc_onnx": "",
    "gsc_engine": "",
    "gsc_jpeg_q": "",
    "gsc_cam": "",
    "gsc_policy": "",
    "gsc_stats": "",
    "gsc_dump": "",
    "cuda_graph": "true",
    "gsc_fast_solve1": "false",
    "gsc_fast_ncand": "0",
    "gsc_fast_preempt": "",
    "gsc_fast_print_pre": "",
    "gsc_fast_ref_sub": "",
    "gsc_fast_preempt_check": "",
    "gsc_fast_print_check": "",
    "log_level": "warn",                # every aigp node's ROS log level (--ros-args --log-level; Alexander 2026-12-08: the INFO stats hid
                                        # when to arm). warn: the phases, verdicts and FAIL/WARN lines on the console, no INFO and no
                                        # settings table (resolved_run.json has it); log_level:=info is the console as before
    "verbose": "false",                # drone.launch.py only: true is the whole console (2026-12-10; without it quiet_console.py's few lines)
    "fly": "false",                    # drone.launch.py only, typed only (ARMING_LAUNCHES below): without fly:=true the run is a dry run
}
LAUNCH_FILE_DEFAULTS = {"drone": {"probe": "true",       # drone.launch.py runs the advisory self-check by default; the others do not
                                  "record_video": "true"},        # ... and records the camera; the look always does (look_plan.py)
                        "gazebo": {"drone": "gollum"}}   # gazebo.launch.py: the drone when args:= names none

# DRY BY DEFAULT (Neel 2026-12-05: "we need to do dry runs potentially with no props running"; the day-one audit's finding 4). The rule of
# the launcher that flew 0185 (./run, removed 2026-12-08; seqlib/args.py NOT_IN_YAML: props-on is typed every time) holds for the ROS graph too: a launch that can
# arm a real FC (ARMING_LAUNCHES) is a DRY RUN -- start_sequence's own --dry-run: the whole graph runs as in flight, the throttle never
# leaves idle, the phases after the engage run on their timers -- unless `fly:=true` is TYPED on its command line. `fly` (and `dry_run`)
# are refused in every yaml (launch_keys.NOT_IN_YAML, args.NOT_IN_YAML), a recorded bundle never carries `fly` into a new launch, and
# fly:= in a launch that cannot arm is refused. The bundle records the outcome (`flight`) and seq.dry_run.
ARMING_LAUNCHES = ("drone",)
DRY_RUN_OPT = "--dry-run"

GSC_DEFAULT_ONNX = "models/learned/gsc_e2l_640x384.qb_int8.onnx"      # the GSC default in every form (Neel 2026-11-17): E2 L INT8 QAT
GSC_DEFAULT_ENGINE = "models/learned/gsc_e2l_640x384.qb_int8.int8.engine"
GSC_DEFAULT_SOURCE = "GSC default (qb INT8)"

# the launch arguments that are the same thing as a node's parameter: launch argument -> [(node, parameter)]. The node's parameter is
# set from the argument (a run file gives it as one OR the other, never both)
LAUNCH_TO_NODE = {
    "frame_deadline_ms": [("estimator", "frame_deadline_ms"), ("gate_detector", "frame_deadline_ms"), ("gsc", "frame_deadline_ms")],
    "fuse_on_arrival": [("estimator", "fuse_on_arrival")],
    "v3_cuda": [("gate_detector", "v3_cuda")],
    "v3_classical_thread": [("gate_detector", "v3_classical_thread")],
    "net_engine": [("gate_detector", "net_engine")],
    "net_topk": [("gate_detector", "net_topk")],
    "cuda_graph": [("gate_detector", "cuda_graph"), ("gsc", "cuda_graph")],
    "sink": [("logger", "sink")],
    "gsc_onnx": [("gsc", "gsc_onnx")],
    "gsc_engine": [("gsc", "gsc_engine")],
    "gsc_jpeg_q": [("gsc", "gsc_jpeg_q")],
    "gsc_cam": [("gsc", "gsc_cam")],
    "gsc_policy": [("gsc", "gsc_policy")],
    "gsc_fast_solve1": [("gsc", "gsc_fast_solve1")],
    "gsc_fast_ncand": [("gsc", "gsc_fast_ncand")],
    "gsc_fast_preempt": [("gsc", "gsc_fast_preempt")],
    "gsc_fast_print_pre": [("gsc", "gsc_fast_print_pre")],
    "gsc_fast_ref_sub": [("gsc", "gsc_fast_ref_sub")],
    "gsc_fast_preempt_check": [("gsc", "gsc_fast_preempt_check")],
    "gsc_fast_print_check": [("gsc", "gsc_fast_print_check")],
    "gsc_green_sms": [("gsc", "gsc_green_sms"), ("ml_gsc", "gsc_green_sms")],
}

# ------------------------------------------------------------------------------------------------------------------ the node parameters
# EVERY output-affecting parameter of every C++ node, with the value the code defaulted to before this table existed (so a run
# launched from a bundle behaves as it did). The bundle's `node_params` has all of them; a node launched from a bundle whose
# `node_params` lacks one REFUSES TO START (aigp_nodes/bundle_params.hpp), instead of using a default in the code. The code keeps
# its defaults only for unit tests and explicit development (`dev_defaults:=true`). tools/ros2/test_run_file.py checks this table
# against the nodes' sources, both ways: a parameter a node reads through bundle_params and the table does not list (or the other way
# round) is a test failure.
# Parameters that only name an OUTPUT FILE of a diagnostic (gsc_stats, gsc_dump, det_stats, ml_stats) or are bench plumbing
# (log_replay's, the recorded camera's) are not here: they change no row.
NODE_PARAMS = {
    "estimator": {"state_source": "filter", "fuse_on_arrival": True, "frame_deadline_ms": 33.3},
    "fc_link": {"port": ""},                                     # "": the bundle's fc.port
    "gate_detector": {"v3_cuda": True, "v3_classical_thread": True, "hold_s": 0.0, "frame_deadline_ms": 33.3,
                      "net_engine": "", "net_topk": 64, "cuda_graph": True,
                      # a stage-D engine's DCC on the CPU (decode rtmo_dcc_cpu, the main net since 2026-11-23): the frame's thread + 2 pool
                      # threads (ml_setup.hpp kDefaultDccThreads); timing only, the corners are bit-identical for any count
                      "net_dcc_threads": 3,
                      # the main net's corners refined on the 960 tap's red edges (native/detector_v2/net_refine.hpp; ml_gsc only):
                      # the switch, the foreign-edge abstain bar (tools/fullres_refine_study.py: the share of red outside the
                      # detection's own ring in a corner's refinement strips), the apparent range past which the net's corners
                      # stay (the gains measured to ~14 m on the ml_gsc bar logs; past it oblique far gates gave wrong fixes, see
                      # net_refine.hpp), and the per-corner noise, native px, that weights a
                      # fit mixing refined and unrefined corners and scales the pose covariance: 1.48 MAD per axis against the
                      # labels of the held-out frodo 0192/0199, gollum 0125/0128/0134 (2026-11-21): every raw net corner 2.35,
                      # refined 0.91 (n 6278; the unrefined ones beside them 2.91, so the raw weight is the generous one)
                      "net_refine": False, "net_refine_foreign_bar": 0.10, "net_refine_max_range_m": 14.0, "net_refine_sigma_raw_px": 2.3,
                      "net_refine_sigma_refined_px": 0.9},
    "image_source": {"restamp": True},
    "gsc": {"gsc_onnx": GSC_DEFAULT_ONNX, "gsc_engine": GSC_DEFAULT_ENGINE, "gsc_fp16": True, "gsc_threads": 4, "gsc_max_hz": 30.0,
            "frame_deadline_ms": 33.3, "gsc_jpeg_q": 0, "gsc_near_owner": True, "gsc_policy": "frame", "gsc_owner_wait_s": 0.5,
            "gsc_max_age_ms": 40.0, "gsc_frame_slack_ms": 1e3 / 30.0, "gsc_oosm_ms": -1.0, "gsc_cam": "",
            "gsc_fast_preempt": "8,64", "gsc_fast_print_pre": "4,16", "gsc_fast_ref_sub": "1,2", "gsc_fast_preempt_check": False,
            "gsc_fast_print_check": False, "gsc_green_sms": 0, "cuda_graph": True, "gsc_fast_solve1": False, "gsc_fast_ncand": 0,
            # E2g ring-bg's bar (gsc_decide G_BG_MAX): 0.50 since 2026-12-08, the venue study (docs/history/decisions.md); 0.25 flew 0185
            "gsc_e2g_bg_max": 0.50},
    "ml_gsc": {"gsc_green_sms": 0},                              # ml_gsc_node's parameter-only node, read before any CUDA work
    "logger": {"sink": "aigplog"},
}
# a node that reads no output-affecting parameter beyond the bundle itself (the bundle IS its configuration): guidance, sequencer
NODES_WITHOUT_PARAMS = ("guidance", "sequencer", "log_replay")

ROS_DEFAULTS = {"domain_id": 0, "rmw": "rmw_fastrtps_cpp", "fastdds_profile": "derived", "gz_partition": "", "fastdds_profiles_file": ""}
# gz_partition: gz-transport's partition and fastdds_profiles_file (repo-relative: Fast DDS's port mapping) of a simulator run that shares its machine; the launch gives
# them, with the domain, to the processes that can only read them from a variable. Simulator runs take them from a committed slot (tools/ros2/sim_isolation.yaml)
# fastdds_profile: "none" (Fast DDS's built-in defaults: no DEFAULT_FASTRTPS_PROFILES.xml in a node's working directory), "shm"
# (config/fastdds_shm: the camera's tap through shared memory, for every graph with GSC), "local" (config/fastdds_local: EVERY process of
# the graph in that directory; shared memory and UDP on 127.0.0.1 only, no multicast: nothing off the machine discovers the graph or is
# discovered by it), or "derived" (drone.launch.py and look.launch.py: local; elsewhere shm with GSC, else none).
# THE DRONE'S GRAPH STAYS ON THE DRONE (Neel, 2026-12-05): the launches that run on the drone (LOCAL_LAUNCHES) are always local; a run file
# or a recorded bundle that says none or shm is refused there (a laptop on the Wi-Fi running a simulator or a replay on domain 0 would
# otherwise reach the drone's graph, both ways: day_one_audit_2026-12-05 finding 6). There is one drone: the domain stays 0.
FASTDDS_PROFILES = ("none", "shm", "local", "derived")
LOCAL_LAUNCHES = ("drone", "look")
LOCAL_PROFILE_FILE = "ros2_ws/src/aigp_nodes/config/fastdds_local/DEFAULT_FASTRTPS_PROFILES.xml"     # repo-relative; installed to share/aigp_nodes/config/fastdds_local
LOCAL_TRANSPORT = "localhost only: shared memory + UDPv4 on 127.0.0.1, unicast discovery on 127.0.0.1, no multicast, builtin transports off"


def _type_of(default):
    return type(default)


def coerce(path, where, name, default, value):
    """`value` (a yaml scalar or a launch-argument string) as the type of `default`; RunFileError on a mismatch"""
    t = _type_of(default)
    try:
        if t is bool:
            if isinstance(value, bool):
                return value
            if isinstance(value, str) and value.strip().lower() in ("true", "false"):
                return value.strip().lower() == "true"
            raise ValueError
        if t is int:
            if isinstance(value, bool):
                raise ValueError
            if isinstance(value, str):
                return int(value.strip())
            if isinstance(value, (int, float)) and float(value) == int(value):
                return int(value)
            raise ValueError
        if t is float:
            if isinstance(value, bool):
                raise ValueError
            return float(value)
        if value is None:
            return ""
        if isinstance(value, (bool, dict, list)):
            raise ValueError
        return str(value)
    except (ValueError, TypeError):
        raise RunFileError(f"{path}: {where}: {name} is a {t.__name__}, not {value!r}") from None


def check_node_params(path, section):
    """a yaml's `node_params:` (None: absent): {node: {param: value}} checked against NODE_PARAMS; RunFileError on an unknown node or
    parameter, or a value of the wrong type"""
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise RunFileError(f"{path}: node_params: must be a mapping of node: {{parameter: value}}")
    out = {}
    for node, params in section.items():
        if node not in NODE_PARAMS:
            raise RunFileError(f"{path}: node_params: unknown node {node!r}; the nodes with parameters are {', '.join(sorted(NODE_PARAMS))}")
        if not isinstance(params, dict):
            raise RunFileError(f"{path}: node_params: {node}: must be a mapping of parameter: value")
        for k, v in params.items():
            if k not in NODE_PARAMS[node]:
                raise RunFileError(f"{path}: node_params: {node}: unknown parameter {k!r}; the parameters are {', '.join(sorted(NODE_PARAMS[node]))}")
            out.setdefault(node, {})[k] = coerce(path, f"node_params: {node}", k, NODE_PARAMS[node][k], v)
    return out


def check_ros(path, section):
    """a yaml's `ros:` (None: absent): {domain_id, rmw, fastdds_profile} (the keys given) checked"""
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise RunFileError(f"{path}: ros: must be a mapping (domain_id, rmw, fastdds_profile)")
    out = {}
    for k, v in section.items():
        if k not in ROS_DEFAULTS:
            raise RunFileError(f"{path}: ros: unknown key {k!r}; the keys are {', '.join(ROS_DEFAULTS)}")
        out[k] = coerce(path, "ros:", k, ROS_DEFAULTS[k], v)
    if "domain_id" in out and not (0 <= out["domain_id"] <= 232):
        raise RunFileError(f"{path}: ros: domain_id {out['domain_id']} is outside DDS's 0..232")
    if "fastdds_profile" in out and out["fastdds_profile"] not in FASTDDS_PROFILES:
        raise RunFileError(f"{path}: ros: fastdds_profile is {' | '.join(FASTDDS_PROFILES)}, not {out['fastdds_profile']!r}")
    return out


# --------------------------------------------------------------------------------------------------------------------------- the files
def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_layer(label, path):
    """{label, path, sha256, content}: a yaml layer's content as read now (what the run used)"""
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    return dict(label=label, path=path, sha256=sha256_text(text), content=text)


def layer_files(argv, runs_dir=None):
    """[(kind, label, path)] of the yaml layers named in start_sequence argv, lowest precedence first: --profile, --run-config, --run-file"""
    from seqlib import launch_keys
    runs_dir = runs_dir or RUNS_DIR
    out = []
    for opt, what in (("--profile", "profile"), ("--run-config", "run config"), ("--run-file", "run file")):
        name = opt_value(argv, opt)
        if not name:
            continue
        p = launch_keys.runs_path(name, runs_dir)
        out.append((what, launch_keys.label(p, runs_dir), p))
    return out


def sections(argv, key, runs_dir=None):
    """the merged `key:` mappings (node_params, ros) of the layers of argv, the later layer's keys winning"""
    import yaml
    out = {}
    for what, label, p in layer_files(argv, runs_dir):
        with open(p, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        sec = cfg.get(key) if isinstance(cfg, dict) else None
        if key == "node_params":
            for node, params in check_node_params(p, sec).items():
                out.setdefault(node, {}).update({k: (v, f"{label} ({what})") for k, v in params.items()})
        elif key == "ros":
            out.update({k: (v, f"{label} ({what})") for k, v in check_ros(p, sec).items()})
    return out


def run_file_argv(run, runs_dir=None):
    """(argv, run_cfg) for a run file: the start_sequence options that name its drone, its profile and itself. The file must name its
    drone (`drone:`): a planned run never takes it from the machine (~/.drone_name)."""
    import yaml
    from seqlib import launch_keys
    runs_dir = runs_dir or RUNS_DIR
    try:
        p = launch_keys.runs_path(run, runs_dir)
    except launch_keys.LaunchKeyError as e:
        raise RunFileError(str(e)) from None
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise RunFileError(f"{p}: expected a mapping of settings")
    if not cfg.get("drone"):
        raise RunFileError(f"{p}: a run file names its drone (`drone: gollum`); a planned run never takes it from the machine")
    argv = ["--drone", str(cfg["drone"])]
    if cfg.get("profile"):
        argv += ["--profile", str(cfg["profile"])]
    rel = os.path.relpath(p, runs_dir)                   # inside runs/: the name under it (the record reads the same on every machine)
    argv += ["--run-file", p if rel.startswith("..") else rel.replace(os.sep, "/")]
    return argv, cfg


# ------------------------------------------------------------------------------------------------------------------------------ the plan
def _split_overrides(items):
    """["node.param=value", ...] -> [(node, param, value string)]"""
    out = []
    for it in items or []:
        if "=" not in it or "." not in it.split("=", 1)[0]:
            raise RunFileError(f"override {it!r}: write node.parameter=value (e.g. gsc.gsc_max_hz=20)")
        k, v = it.split("=", 1)
        node, param = k.split(".", 1)
        out.append((node.strip(), param.strip(), v.strip()))
    return out


def launch_layers(argv, runs_dir=None):
    """{key: (value, source)} from the `launch:` of the layers of argv (profile, run config, run file; later wins)"""
    from seqlib import launch_keys
    out = {}
    try:
        layers = launch_keys.layers(argv, runs_dir or RUNS_DIR)
    except launch_keys.LaunchKeyError as e:
        if "no run yaml" in str(e):                      # a layer that is not there: start_sequence's parser refuses it, naming it
            return out
        raise
    for src, sec in layers:
        out.update({k: (v, src) for k, v in sec.items()})
    return out


def resolve_launch_args(argv, launch="drone", typed=None, base=None, runs_dir=None, mode_default=None, declared=None):
    """EVERY launch argument as (value, source): the launch file's default (LAUNCH_DEFAULTS), the yaml layers' `launch:`, then the
    command line's (`typed`: {key: string}); `base` ({key: (value, source)}, a recorded bundle's launch_args) replaces the defaults and
    layers. Returns (launch_args, overrides): overrides lists each typed argument that is not the value it replaces."""
    from seqlib import launch_keys
    cur = {k: (v, "launch default") for k, v in LAUNCH_DEFAULTS.items()}
    cur.update({k: (v, "launch default") for k, v in LAUNCH_FILE_DEFAULTS.get(launch, {}).items()})
    if declared:                                         # a launch that did not note the typed arguments: the values its launch file declares
        cur.update({k: (str(v), "launch default") for k, v in declared.items() if k in cur})
    if mode_default is not None:                         # bundle.py with plain start_sequence options: no mode's options are added
        cur["detector_mode"] = (mode_default, "bundle.py: the options as given (no detector mode)")
    if base is None:
        cur.update(launch_layers(argv, runs_dir))
    else:
        cur.update(base)
    overrides = []
    for k, v in (typed or {}).items():
        if k not in LAUNCH_DEFAULTS:
            continue                                     # run:=, bundle:=, args:= and the like: the way in, not a setting
        was = cur[k]
        cur[k] = (str(v), "command line")
        if str(was[0]) != str(v):
            overrides.append(dict(key=f"launch.{k}", value=str(v), was=str(was[0]), was_source=was[1], source="command line"))
    for k, other in (("gsc_onnx", "gsc_engine"), ("gsc_engine", "gsc_onnx")):     # a record's default pair is not half replaced
        if k in (typed or {}) and other not in typed and cur[other][1] == GSC_DEFAULT_SOURCE:
            cur[other] = (LAUNCH_DEFAULTS[other], "launch default")
    if not cur["gsc_onnx"][0] and not cur["gsc_engine"][0]:     # neither named: the qb INT8 pair (one only: the other derives from it)
        cur["gsc_onnx"] = (GSC_DEFAULT_ONNX, GSC_DEFAULT_SOURCE)
        cur["gsc_engine"] = (GSC_DEFAULT_ENGINE, GSC_DEFAULT_SOURCE)
    unknown = sorted(set(cur) - set(LAUNCH_DEFAULTS))
    if unknown:
        raise RunFileError(f"launch arguments not in run_file.LAUNCH_DEFAULTS: {unknown}")
    return cur, overrides


def set_from_launch(launch_args, vals, src, only=LAUNCH_TO_NODE):
    """The launch arguments of `only` that are node parameters, into vals / src ({node: {param: ..}}). Returns {(node, param): (argument, its source)}"""
    from_launch = {}
    for arg in LAUNCH_TO_NODE:
        if arg not in only:
            continue
        v, s = launch_args[arg]
        if v == "" and arg not in ("gsc_cam", "net_engine", "gsc_onnx", "gsc_engine"):
            continue                                     # not set by any layer: the node's own value stands
        if v == "" and arg in ("gsc_onnx", "gsc_engine") and s == "launch default":
            continue
        for node, p in LAUNCH_TO_NODE[arg]:
            vals.setdefault(node, {})[p] = coerce("launch", f"launch: {arg}", arg, NODE_PARAMS[node][p], v)
            src.setdefault(node, {})[p] = f"launch argument {arg} ({s})"
            from_launch[(node, p)] = (arg, s)
    if ("gsc_onnx" in only or "gsc_engine" in only) and launch_args["gsc_onnx"][0] != GSC_DEFAULT_ONNX:
        # another GSC net named: the default pair's other half does not stay beside it (no engine: the node derives it from the ONNX)
        for k in ("gsc_onnx", "gsc_engine"):
            vals.setdefault("gsc", {})[k] = launch_args[k][0]
            src.setdefault("gsc", {})[k] = f"launch argument {k} ({launch_args[k][1]})"
    return from_launch


def apply_overrides(vals, src, overrides):
    """override:= ("node.parameter=value") into vals / src; the records of what changed"""
    ovr = []
    for node, p, raw in _split_overrides(overrides):
        if node not in NODE_PARAMS or p not in NODE_PARAMS[node]:
            raise RunFileError(f"override {node}.{p}: not a node parameter of run_file.NODE_PARAMS")
        was = vals.get(node, {}).get(p)
        vals.setdefault(node, {})[p] = coerce("override", f"{node}.{p}", p, NODE_PARAMS[node][p], raw)
        src.setdefault(node, {})[p] = "command line (override:=)"
        ovr.append(dict(key=f"node_params.{node}.{p}", value=vals[node][p], was=was, source="command line (override:=)"))
    return ovr


def check_shared(vals):
    """the same setting in two nodes must agree where one process hosts both"""
    for p in ("frame_deadline_ms", "cuda_graph", "gsc_green_sms"):
        seen = {vals[n][p] for n in vals if p in vals[n]}
        if len(seen) > 1:
            raise RunFileError(f"node_params: {p} differs between nodes: " + ", ".join(f"{n} {vals[n][p]}" for n in vals if p in vals[n]))


def resolve_node_params(launch_args, argv, overrides=None, runs_dir=None):
    """({node: {param: value}}, {node: {param: source}}, overrides list): every parameter of NODE_PARAMS, explicit. A parameter is the
    node's default, or the launch argument that is the same setting, or the yaml layers' `node_params:`, or `overrides` (typed,
    "node.parameter=value"). A parameter set by BOTH a launch argument and a node_params key (a yaml layer's) is refused."""
    vals = {n: dict(p) for n, p in NODE_PARAMS.items()}
    src = {n: {k: "node default (run_file.NODE_PARAMS)" for k in p} for n, p in NODE_PARAMS.items()}
    from_launch = set_from_launch(launch_args, vals, src)
    layered = sections(argv, "node_params", runs_dir)
    for node, params in layered.items():
        for p, (v, s) in params.items():
            if (node, p) in from_launch and from_launch[(node, p)][1] not in ("launch default", GSC_DEFAULT_SOURCE):
                raise RunFileError(f"{s}: node_params: {node}.{p} is also the launch argument {from_launch[(node, p)][0]} "
                                   f"({from_launch[(node, p)][1]}): set it once")
            vals[node][p] = v
            src[node][p] = s
    ovr = apply_overrides(vals, src, overrides)
    check_shared(vals)
    return vals, src, ovr


def local_profile_record():
    """{file (repo-relative), sha256, transport}: the local profile as the repository has it (the launch checks the installed copy
    against this sha256; each node records the file it loaded and its sha256 in its params event)"""
    with open(os.path.join(REPO, LOCAL_PROFILE_FILE), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return dict(fastdds_profile_file=LOCAL_PROFILE_FILE, fastdds_profile_sha256=sha, transport=LOCAL_TRANSPORT)


def check_local(launch, ros, where):
    """RunFileError when a launch that runs on the drone (LOCAL_LAUNCHES) would start a graph that is not localhost-only"""
    if launch in LOCAL_LAUNCHES and ros.get("fastdds_profile") != "local":
        raise RunFileError(f"{where}: ros: fastdds_profile {ros.get('fastdds_profile')!r}, but the {launch} launch's graph stays on the drone "
                           "(Neel 2026-12-05): write `fastdds_profile: local` (or leave it out: derived is local here), or make the bundle again")


def resolve_ros(argv, launch_args, runs_dir=None, launch="drone"):
    """the bundle's `ros`: {domain_id, rmw, fastdds_profile (none | shm | local), source: {key: where}}; `derived` is local in the launches
    that run on the drone (LOCAL_LAUNCHES), elsewhere shm with GSC, else none. A local transport also records its profile file, sha256 and
    what it allows (`transport`)"""
    ros = {k: (v, "default") for k, v in ROS_DEFAULTS.items()}
    ros.update(sections(argv, "ros", runs_dir))
    prof, psrc = ros["fastdds_profile"]
    if prof == "derived" and launch in LOCAL_LAUNCHES:
        prof, psrc = "local", f"derived: local in the {launch} launch (the drone's graph stays on the drone, Neel 2026-12-05)"
    elif prof == "derived":
        mode = launch_args["detector_mode"][0]
        gsc = DETECTOR_MODES[mode]["gsc"] if mode in DETECTOR_MODES else launch_args["gsc"][0].lower() == "true"
        prof, psrc = ("shm" if gsc else "none"), "derived: shm with GSC (the camera's tap through shared memory), else none"
    out = dict(domain_id=ros["domain_id"][0], rmw=ros["rmw"][0], fastdds_profile=prof,
               gz_partition=ros["gz_partition"][0], fastdds_profiles_file=ros["fastdds_profiles_file"][0],
               source=dict(domain_id=ros["domain_id"][1], rmw=ros["rmw"][1], fastdds_profile=psrc,
                           gz_partition=ros["gz_partition"][1], fastdds_profiles_file=ros["fastdds_profiles_file"][1]))
    if prof == "local":
        out.update(local_profile_record())
    check_local(launch, out, psrc)
    if prof == "local" and out["fastdds_profiles_file"]:
        raise RunFileError(f"{psrc}: ros: fastdds_profile local and fastdds_profiles_file {out['fastdds_profiles_file']!r}: one profile per process")
    return out


def gsc_process(launch_args):
    """GSC runs as gsc_node, a process of its own (aigp_launch_common.py gate_executables), so PREFLIGHT has to ask whether it is up;
    inside ml_gsc_node no camera frame goes out before GSC is. With no mode (none, or empty) drone.launch.py starts no GSC, whatever gsc:= says"""
    m = DETECTOR_MODES.get(launch_args["detector_mode"][0].strip())
    combined = launch_args["ml_gsc_combined"][0].strip().lower() in ("1", "true", "yes")
    return bool(m) and m["gsc"] and not (m["detector"] == "learned" and combined)


def build_argv(args_argv, launch_args, mode, run_drone=None):
    """start_sequence argv with the mode's options, the launch's fc_dump and a typed drone:= added. `run_drone`: the run file's `drone:`.
    A drone:= TYPED for another drone (a launch file's default is not) clears the yamls' fc_dump, which names a dump of the file's drone,
    unless fc_dump:= is typed too: --fc-dump "" takes the typed drone's only dump, or refuses (seqlib/link.py resolve_fc_dump)"""
    argv = list(args_argv)
    if mode:
        argv = with_mode_opts(argv, mode)
    fc_dump = (launch_args["fc_dump"][0] or "").strip()
    drone, src = launch_args["drone"]
    if run_drone and drone and src == "command line" and drone != run_drone:
        argv += ["--drone", drone]
        if not fc_dump or launch_args["fc_dump"][1] != "command line":
            return argv + ["--fc-dump", ""]
    if fc_dump:
        typed = opt_value(argv, "--fc-dump")
        if typed is not None and typed != fc_dump:
            raise RuntimeError(f"aigp launch: fc_dump:={fc_dump} and args:= --fc-dump {typed} name different dumps")
        if typed is None:
            argv += ["--fc-dump", fc_dump]
    return argv


def run_snapshot(given, argv, runs_dir=None, bench_case=None):
    """the bundle's `run`: how the run was named, and the CONTENT of every yaml layer it resolved (sha256 + text), the run file first"""
    layers = [read_layer(f"{label} ({what})", p) for what, label, p in layer_files(argv, runs_dir)]
    out = dict(given=given, argv=list(argv), layers=layers)
    for what in ("run file",):
        mine = [lay for lay in layers if lay["label"].endswith(f"({what})")]
        if mine:
            out["file"] = dict(mine[-1])
    if bench_case:
        out["bench_case"] = dict(read_layer("bench_replay case", bench_case))
    return out


def plan(*, launch="drone", run=None, args=None, bundle=None, typed=None, override=None, default_drone="", runs_dir=None, mode_default=None, declared=None):
    """Everything a launch resolves BEFORE it makes the bundle (pure Python, no ROS): {launch_args {k: (value, source)}, overrides,
    argv (start_sequence options, mode options and fc_dump added), mode, node_params (+ sources), ros, run (the snapshot)}.
    One of `run` (a run file), `args` (start_sequence options as a string) or `bundle` (a recorded bundle: its launch_args and its
    argv; the typed arguments override them) names the run. `typed` {launch arg: string} are the command line's arguments."""
    typed = {k: v for k, v in (typed or {}).items() if v is not None}
    base = run_drone = None
    if bundle is not None:
        b = bundle
        argv = [str(x) for x in b.get("argv") or []]
        if isinstance(b.get("launch_args"), dict):
            srcs = b.get("launch_args_source") or {}
            base = {k: (str(v), srcs.get(k, "the bundle")) for k, v in b["launch_args"].items()}
            for k in LAUNCH_DEFAULTS:                    # a key a newer table has and the bundle lacks: its default, said so
                base.setdefault(k, (LAUNCH_DEFAULTS[k], "launch default (not in the bundle)"))
            # props-on is typed at EVERY launch: a recorded run that flew relaunches dry unless fly:=true is typed again
            base["fly"] = (LAUNCH_DEFAULTS["fly"], "launch default (props-on is typed every launch, never taken from a record)")
            # so is a bench replay: a recorded one relaunched in the cage would play its log in place of the FC link and the camera
            base["bench_replay"] = (LAUNCH_DEFAULTS["bench_replay"], "launch default (typed every launch, never taken from a record)")
        given = b.get("run", {}).get("given") if isinstance(b.get("run"), dict) else None
        if typed.get("drone") and typed["drone"] != b.get("drone"):
            raise RunFileError(f"drone:={typed['drone']}: the recorded bundle was made for {b.get('drone')}; launch the run file with drone:= instead")
    elif run:
        argv, cfg = run_file_argv(run, runs_dir)
        run_drone = str(cfg["drone"])
        given = run
    else:
        argv = shlex.split(args or "")
        if not argv:
            raise RuntimeError("aigp launch: give run:=FILE, bundle:=FILE or args:=\"<start_sequence options>\"")
        named, drone = opt_value(argv, "--drone"), default_drone or typed.get("drone")
        if drone and named is None:
            argv = ["--drone", drone] + argv
        elif typed.get("drone") and not default_drone and typed["drone"] != named:
            raise RunFileError(f"drone:={typed['drone']} and args:= --drone {named} name different drones")
        given = None
    la, ovr = resolve_launch_args(argv, launch, typed, base, runs_dir, mode_default, declared)
    mode = la["detector_mode"][0]
    known = mode in DETECTOR_MODES                       # an unknown mode (auto, removed) is refused by the launch's detector_mode(), with its reason
    full = argv if bundle is not None else build_argv(argv, la, mode if known else None, run_drone)
    full, flight = flight_form(launch, la, full, recorded=bundle is not None, plain=mode_default is not None)
    if bundle is not None:                               # a recorded bundle: what the mode did then
        dmo = bundle.get("detector_mode_options")
    elif known:
        check_run_file_agrees_with_mode(mode, full, runs_dir)
        dmo = mode_record(mode, argv, full, runs_dir)
    else:
        dmo = None
    if bundle is not None:                               # a recorded bundle: argv already has the mode's options
        if isinstance(bundle.get("node_params"), dict):  # its node_params stand, but for the arguments typed now and override:=
            np_ = {n: dict(v) for n, v in bundle["node_params"].items()}
            nps = {n: dict(v) for n, v in (bundle.get("node_params_source") or {}).items()}
            set_from_launch(la, np_, nps, typed)
            nov = apply_overrides(np_, nps, override)
            check_shared(np_)
        else:
            np_, nps, nov = resolve_node_params(la, argv, override, runs_dir)
        ros = dict(bundle["ros"]) if isinstance(bundle.get("ros"), dict) else resolve_ros(argv, la, runs_dir, launch)
        check_local(launch, ros, "the recorded bundle")
        snap = bundle.get("run") if isinstance(bundle.get("run"), dict) else None
    else:
        np_, nps, nov = resolve_node_params(la, full, override, runs_dir)
        ros = resolve_ros(full, la, runs_dir, launch)
        bench = la["bench_replay"][0]
        snap = run_snapshot(given, full, runs_dir, os.path.expanduser(bench) if bench else None)
    return dict(launch_args=la, overrides=ovr + nov, argv=full, mode=(mode if known else None), node_params=np_, node_params_source=nps, ros=ros, run=snap,
                detector_mode_options=dmo, flight=flight, launch=launch, plain=mode_default is not None)


def flight_form(launch, la, argv, recorded=False, plain=False):
    """(argv, flight): DRY BY DEFAULT in the launches that can arm (ARMING_LAUNCHES): start_sequence's --dry-run is added unless
    `fly:=true` was typed on the command line. A recorded bundle's argv (relaunched from resolved_run.json / bundle:=) is decided again
    here, its --dry-run dropped first. `flight` (None in the other launches): {fly, dry_run, source} for the bundle and the banner; the
    options can still make a fly:=true run dry (--bench, --watch, --walk: start_sequence forces --dry-run), which the bundle's seq.dry_run
    then says. `plain`: bundle.py with plain start_sequence options (`-- OPTIONS`, the simulators' and tests' bundles): the options as
    given, --dry-run only when they say it (fly:=true is refused there: it would change nothing)."""
    v, src = la["fly"]
    if str(v).strip().lower() not in ("true", "false"):
        raise RunFileError(f"fly:={v}: true or false (props on only with fly:=true, typed)")
    fly = str(v).strip().lower() == "true"
    if plain:
        if fly:
            raise RunFileError("fly=true with plain start_sequence options (bundle.py -- OPTIONS): the options are taken as given; "
                               "a drone run is resolved from its run file (--run FILE --set fly=true)")
        return argv, None
    if launch not in ARMING_LAUNCHES:
        if fly:
            raise RunFileError(f"fly:=true: the {launch} launch cannot arm a real FC; fly:= is drone.launch.py's")
        return argv, None
    if fly and src != "command line":                 # unreachable by construction (no yaml carries it, a record never does): refused anyway
        raise RunFileError(f"fly true from {src}: props-on is typed on the command line, every launch")
    argv = list(argv)
    if recorded:
        argv = [x for x in argv if x != DRY_RUN_OPT]
    elif fly and DRY_RUN_OPT in argv:
        raise RunFileError("fly:=true and args:= ... --dry-run: one or the other (without fly:=true the drone launch is a dry run anyway)")
    if not fly and DRY_RUN_OPT not in argv:
        argv.append(DRY_RUN_OPT)
    if fly:
        return argv, dict(fly=True, dry_run=False, source="fly:=true typed on the command line: PROPS ON")
    return argv, dict(fly=False, dry_run=True, source="no fly:=true on the command line: a DRY RUN (start_sequence --dry-run: the throttle "
                                                      "never leaves idle, the phases after the engage run on their timers)")


def apply_flight(bundle, pl):
    """a GIVEN bundle (bundle:=, run:=<resolved_run.json>) launched by an arming launch: its argv, seq.dry_run and `flight` decided by
    this launch's command line (the plan), not by the record. seq.bench keeps a run dry (start_sequence: --bench implies --dry-run)"""
    fl = pl.get("flight")
    if not fl:
        return bundle
    bundle["argv"] = list(pl["argv"])
    seq = bundle.setdefault("seq", {})
    seq["dry_run"] = bool(fl["dry_run"] or seq.get("bench"))
    bundle["flight"] = dict(fl)
    return bundle


# --------------------------------------------------------------------------------------------------------------------- the bundle's record
def sections_for_bundle(pl):
    """the keys a plan adds to the bundle (tools/ros2/bundle.py): run, launch_args (+ launch_args_source), node_params
    (+ node_params_source), ros, overrides, detector_mode_options (what the detector mode added to the options, and what that replaced)"""
    out = {"run": pl["run"],
           "launch_args": {k: v[0] for k, v in sorted(pl["launch_args"].items())},
           "launch_args_source": {k: v[1] for k, v in sorted(pl["launch_args"].items())},
           "node_params": pl["node_params"], "node_params_source": pl["node_params_source"],
           "ros": pl["ros"], "overrides": pl["overrides"], "detector_mode_options": pl.get("detector_mode_options"),
           "flight": pl.get("flight")}
    return {k: v for k, v in out.items() if v is not None}


def resolved_run(bundle, facts=None):
    """resolved_run.json's content: the record a run can be reproduced from. `bundle`: the bundle as made (before the launch's own
    facts); `facts`: what the launch added (launch_settings' models, the self-check's verdict, the process layout ...)"""
    text = json.dumps(bundle, indent=1, sort_keys=False)
    return {"schema": SCHEMA,
            "run": bundle.get("run"), "argv": bundle.get("argv"),
            "launch_args": bundle.get("launch_args"), "launch_args_source": bundle.get("launch_args_source"),
            "node_params": bundle.get("node_params"), "node_params_source": bundle.get("node_params_source"),
            "ros": bundle.get("ros"), "overrides": bundle.get("overrides"),
            "detector_mode_options": bundle.get("detector_mode_options"), "flight": bundle.get("flight"),
            "facts": facts or {}, "bundle_sha256": sha256_text(text), "bundle": bundle}


def load_resolved(path):
    """the bundle (a dict) a resolved_run.json holds, its sha256 checked; RunFileError when it is not one or was edited"""
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    if not isinstance(r, dict) or r.get("schema") != SCHEMA or not isinstance(r.get("bundle"), dict):
        raise RunFileError(f"{path}: not a resolved_run.json (schema {SCHEMA})")
    if sha256_text(json.dumps(r["bundle"], indent=1, sort_keys=False)) != r.get("bundle_sha256"):
        raise RunFileError(f"{path}: its bundle does not match its bundle_sha256 (edited after the run)")
    return r["bundle"]


def is_resolved(path):
    return os.path.basename(str(path)).endswith(".json")


def summary(bundle, facts=None):
    """the resolved settings as a short text (the launch prints it; bundle.py --print prints it): every launch argument and node
    parameter with its source, the transport, the layers' hashes and the overrides -- not the big tables of the bundle"""
    out = []
    run = bundle.get("run") or {}
    out.append(f"run: {run.get('given') or '(args:=)'}  drone {bundle.get('drone')}")
    fl = bundle.get("flight")
    if fl:
        dry = bool((bundle.get("seq") or {}).get("dry_run", fl.get("dry_run")))
        out.append(("FLIGHT: DRY RUN (seq.dry_run true): " if dry else "FLIGHT: FLY, PROPS ON (seq.dry_run false): ") + str(fl.get("source")))
    for lay in run.get("layers") or []:
        out.append(f"  layer {lay['label']}  sha256 {lay['sha256'][:12]}")
    out.append(f"  start_sequence options: {' '.join(shlex.quote(str(x)) for x in bundle.get('argv') or [])}")
    ct = bundle.get("camera_tilt")
    if ct:
        out.append(f"camera tilt planned {ct['planned_deg']:g} deg (pad refuses beyond +-{ct['pad_tol_deg']:g}): "
                   f"table {ct['table']} sha256 {ct['table_sha256'][:12]}")
    out.append("launch arguments (value  <- source):")
    srcs = bundle.get("launch_args_source") or {}
    for k, v in sorted((bundle.get("launch_args") or {}).items()):
        out.append(f"  {k:<24} {v!s:<40} <- {srcs.get(k, '?')}")
    out.append("node parameters (value  <- source):")
    nps = bundle.get("node_params_source") or {}
    for node, params in sorted((bundle.get("node_params") or {}).items()):
        for k, v in sorted(params.items()):
            out.append(f"  {node}.{k:<28} {v!s:<34} <- {(nps.get(node) or {}).get(k, '?')}")
    ros = bundle.get("ros") or {}
    rs = ros.get("source") or {}
    if ros.get("gz_partition") or ros.get("fastdds_profiles_file"):
        out.append(f"ros isolation: gz partition {ros.get('gz_partition')!r} ({rs.get('gz_partition')}), Fast DDS profiles {ros.get('fastdds_profiles_file')!r} "
                   f"({rs.get('fastdds_profiles_file')}); given to the graph's processes by the launch")
    out.append(f"ros: domain_id {ros.get('domain_id')} ({rs.get('domain_id')}), rmw {ros.get('rmw')} ({rs.get('rmw')}; expected, recorded and "
               f"warned about, never set), fast dds profile {ros.get('fastdds_profile')} ({rs.get('fastdds_profile')})")
    if ros.get("transport"):
        out.append(f"  transport: {ros['transport']} ({ros.get('fastdds_profile_file')}, sha256 {str(ros.get('fastdds_profile_sha256'))[:12]})")
    dmo = bundle.get("detector_mode_options")
    if dmo:
        out.append(f"detector mode {dmo['mode']} adds to the start_sequence options (they outrank every yaml):")
        for o in dmo["options"]:
            rep = "; ".join(f"replaces {r['layer']}: {r['value']!r}" for r in o["replaces"])
            out.append(f"  {o['option']:<34} {'added by the mode' if o['injected'] else 'already on the command line'}" + (f"  ({rep})" if rep else ""))
        rc = dmo.get("run_config")
        if rc:
            changed = [p for p in rc["params"] if p["value"] != p["replaces"]]
            out.append(f"  {rc['option']:<34} {'layered by the mode' if rc['injected'] else 'already on the command line'}: {len(rc['params'])} "
                       f"parameters, {len(changed)} differ from what was below it (resolved_run.json: detector_mode_options.run_config.params)")
    ov = bundle.get("overrides") or []
    out.append("overrides: " + ("none" if not ov else ""))
    for o in ov:
        out.append(f"  {o['key']} = {o['value']}  (was {o.get('was')!r}; {o['source']})")
    for k, v in (facts or {}).items():
        out.append(f"{k}: {v}")
    return "\n".join(out)
