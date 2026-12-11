"""What the AIGP launch files share: the configuration bundle and the nodes' common parameters.

Every node takes one parameter, `bundle`: the file tools/ros2/bundle.py writes from a
start_sequence command line (every YAML layer, the profile and params.yaml resolved once). A
launch is given a RUN FILE (`run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml`, day one's; 2026-11-20: ONE yaml fully determines the run -- seqlib/run_file.py),
or that bundle file (`bundle:=FILE`), or the command line itself (`args:="--drone gollum --profile course_0185"`), in which case the
bundle is made here, before any node starts.

THE RUN IS RESOLVED ONCE, HERE, AND WRITTEN DOWN (2026-11-20): every launch argument (run_file.LAUNCH_DEFAULTS, the run file's `launch:`,
then the command line), every output-affecting node parameter (run_file.NODE_PARAMS, the file's `node_params:`) and the DDS transport
(`ros:`) go into the bundle (`launch_args`, `node_params`, `ros`, each with its source) together with the CONTENT of the run file and
its layers (`run`) and the arguments typed on the command line (`overrides`); the nodes read their values from the bundle, never
from a code default; the launch prints the resolution and writes it as resolved_run.json beside the bundle (the logger copies both into
the run). An argument typed on the command line still wins, and is listed under `overrides`.

THE DETECTOR MODES (2026-11-09; every launch file with a mode; the table is seqlib/run_file.py DETECTOR_MODES): `detector_mode:=` picks the gate nodes and the
fusion that goes with them, in one switch.

    v3       the V3 classical detector (vision_node, --gate-detector V3); the fusion as flown (--gate-map-preset none)
    v3_gsc   V3 + GSC (gsc_node beside it, V3 the primary its ownership rules are keyed on); --gate-map-preset gpn
    ml_gsc   the main net + GSC, the default (ml_gsc_node, one process, C++ / TensorRT; ml_gsc_combined:=false: ml_vision_node + gsc_node; runs/detector/ml_main_net.yaml:
             --gate-detector learned, --gate-map-preset gpn)
    ml       the main net alone (2026-12-06, Neel: "yes add the ML-only mode"): ml_vision_node, no GSC node; the main net and its
             options exactly as ml_gsc (the same run config, --gate-detector learned, --gate-map-preset gpn, so the fusion treats its
             rows as under ml_gsc; there are simply no partial rows). The backup if GSC misbehaves on the Orin
    v1pv2_gsc V1pV2 + GSC (2026-12-06, Neel: "can we add a v1pv2 + GSC mode then, no reason not to"): vision_node with
             --gate-detector V1pV2 (the classical detector 0185 flew, none of V3's arms) beside gsc_node, exactly as v3_gsc;
             --gate-map-preset gpn

The mode that is set is the mode that runs. There is no auto mode (removed 2026-11-10: `detector_mode:=auto` is refused): nothing
here ever switches the mode, silently or otherwise. Every launch file with a mode (drone, gazebo, replay) defaults to ml_gsc as one
process with GSC on qb INT8 (Neel, 2026-11-23: "why don't we make that the default then at 30 fps?" ... "ML GSC not v3": the main net
and GSC run concurrently on every frame, so the chain fits 30 fps at 25 W; it reverts the v3_gsc default of earlier that day, which came
from a serial-sum estimate). v3, v3_gsc, ml and v1pv2_gsc stay
selectable (docs/runbooks/use-gsc.md, "Flying another detector"), but every file in runs/planned/ is ml_gsc (Alexander, 2026-12-10).

THE SELF-CHECK (`probe:=true`, default true on drone.launch.py, false on gazebo/replay; only for ml_gsc): mode_probe
(src/mode_probe.cpp, docs/runbooks/mode-probe.md) times the ml_gsc form that runs (one process or two: ONE PROCESS OR TWO below)
on a canned clip at the camera rate BEFORE the graph is built. It is advisory: pass -> one "self-check passed" line; fail, or could not run (no binary, no clip, timeout, crash,
no verdict) -> a loud multi-line WARNING banner, and ml_gsc runs anyway as set. `probe_strict:=true` aborts the launch with the
reasons instead of warning (still never switching). v3 / v3_gsc / ml / v1pv2_gsc are never probed by the launch (it times ml_gsc only;
mode_probe --mode times every mode, and tools/preflight_day_one.py --all-modes runs it on each). probe_clip:=,
probe_camera_hz:=, probe_margin:=, probe_force:=, probe_timeout_s:= (mode_arguments). The verdict: the bundle's `mode_probe` key
(with advisory: true and mode_run) and <runs_dir>/mode_probe/verdict_<stamp>.json. mode_probe's own `choice` field (ml_gsc /
v3_gsc) is read here only as pass / fail.

ONE PROCESS OR TWO (`ml_gsc_combined:=`, 2026-11-11; ml_gsc only; default true in every launch since 2026-11-12): false runs ml_gsc as
two processes, ml_vision_node
(the camera + the main net) and gsc_node, GSC reading the picture and the main net's frames over DDS. true runs ml_gsc_node: the same
three classes in ONE process, both TensorRT engines on the same frame on two CUDA streams (the main net's at the highest priority, GSC's
at the lowest), the main net's sightings published the moment they are done, GSC's cascade rule (gsc_policy) evaluated on the main
net's frames in process. The mode is ml_gsc either way; the switch only picks the process layout. It applies to ml_gsc only: with
v3 / v3_gsc / ml / v1pv2_gsc (or no GSC) it is ignored, with a note on the console. The self-check times the form that runs (mode_probe --form one |
two; the verdict's inputs.form says which), and every ml_gsc bundle records the form that ran (key `ml_gsc_form`: form_run, combined,
gsc_green_sms). `gsc_green_sms:=N` (diagnostics only, default 0: off; one process only): ml_gsc_node's whole process in one CUDA green context
of N SMs, passed to the self-check too (mode_probe --gsc-green-sms).

`detector_mode:=none` (2026-11-21; ROS 2 Humble's `ros2 launch` refuses an empty value on the command line, so the empty mode has a
name; empty still means the same, e.g. from a run yaml or a LaunchDescription include) is the graph as before: `detector:=` and `gsc:=` as given. With a mode, `detector:=`/`gsc:=`
may be given only as the mode has them. A bundle made here from `args:=` gets the mode's options (an option typed in args:= that
says otherwise is refused); a `bundle:=` given is checked against the mode and refused when it was made for another. The main net
runs on TensorRT in every live graph (ml_detector_node's C++ class, inside ml_vision_node or ml_gsc_node; no Python on the path).
"""
import os
import shlex
import subprocess
import sys
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


_QUIET = False            # the drone launch without verbose:=true (console_actions): say() prints nothing, the warnings are one line each


def console_actions(context):
    """the drone launch's console (2026-12-10): quiet (quiet_console.py: the run's facts, what is done, every warning and error) unless
    verbose:=true, or log_level:=info / debug, asks for the console as it was. The actions that go before the nodes'; [] when verbose"""
    global _QUIET
    _QUIET = not (_truthy(_arg(context, "verbose")) or _arg(context, "log_level") in ("debug", "info"))
    if not _QUIET:
        return []
    import quiet_console
    return quiet_console.install()


def say(text):
    """a line of the launch's own progress: not on the quiet console"""
    if not _QUIET:
        print(text, flush=True)


def alert(text, quiet=None, label="WARNING"):
    """a warning or an error: on every console; `quiet`, when given, is its one line on the quiet one"""
    if _QUIET:
        import quiet_console
        text = quiet_console.row(label, quiet or text)
    print(text, flush=True)


def repo_dir():
    """The repository this workspace was built from (aigp_nodes records it at build time)."""
    with open(os.path.join(get_package_share_directory("aigp_nodes"), "repo_path.txt"), encoding="utf-8") as f:
        return f.read().strip()


def arguments():
    return [
        DeclareLaunchArgument("run", default_value="", description="the run file: runs/planned/NAME.yaml (or a path), or the resolved_run.json "
                              "of an earlier run (in replay.launch.py run:= is the recording's directory instead). ONE file determines the run (seqlib/run_file.py); tools/ros2/bundle.py --run FILE --print shows "
                              "what it resolves to"),
        DeclareLaunchArgument("override", default_value="", description="node parameters typed on the command line, node.parameter=value "
                              "separated by ';' (e.g. gsc.gsc_max_hz=20;estimator.fuse_on_arrival=false); each is listed under `overrides`"),
        DeclareLaunchArgument("bundle", default_value="", description="the configuration bundle (tools/ros2/bundle.py --out)"),
        DeclareLaunchArgument("args", default_value="", description="start_sequence options, when no bundle is given"),
        DeclareLaunchArgument("fc_dump", default_value="",
                              description="the FC dump the bundle reads (bundle.py --fc-dump): a dump_all.txt, its folder, or a folder under "
                                          "onboard/fc_config/<drone>/. Empty: the drone's only dump; two or more and "
                                          "none named is refused, listing them. Recorded, with its sha256, in launch_settings"),
        DeclareLaunchArgument("sink", default_value="aigplog",
                              description="the logger's sink: aigplog (default) | rosbag2 (adds bag/ to the run: about as much "
                                          "logger CPU again and 5x the bytes, measured on a laptop)"),
        DeclareLaunchArgument("log_level", default_value="warn",
                              description="every aigp node's ROS log level (--ros-args --log-level): debug | info | warn (default "
                                          "since 2026-12-08) | error | fatal. warn: the console keeps the phases, the verdicts and every "
                                          "FAIL / WARN, without the nodes' INFO lines or the settings table (resolved_run.json has it); "
                                          "info: as before. The run's events.txt and flight log are the same at every level"),
    ]


# detector_mode:= -> the gate nodes, and the start_sequence options the bundle needs: seqlib/run_file.py DETECTOR_MODES (moved there
# 2026-11-20 so bundle.py can resolve a run file without ROS)
AUTO = "auto"                                           # removed 2026-11-10: refused by detector_mode()
NO_MODE = "none"                                        # detector_mode:=none == empty: no mode (a command line cannot carry an empty value on Humble)


# the default detector (Neel, 2026-11-23: "why don't we make that the default then at 30 fps?" ... "ML GSC not v3"): ml_gsc, as one
# process (ml_gsc_node, DEFAULT_COMBINED), GSC on qb INT8 (gsc_net_files), in EVERY launch file with a mode. The main net and GSC run
# concurrently on every frame (GSC's rows are used only where the main net has no range-trusted fix), so the chain is judged under
# overlap, never as a serial sum; the v3_gsc default of earlier that day (a serial-sum estimate) is reverted. v3_gsc is one
# `detector_mode:=v3_gsc` (or a run yaml's `launch:`) away
DEFAULT_MODE = "ml_gsc"
DEFAULT_COMBINED = "true"


def mode_arguments(default_mode=DEFAULT_MODE, default_probe="false", default_combined=DEFAULT_COMBINED):
    return [
        DeclareLaunchArgument("detector_mode", default_value=default_mode,
                              description="v3 | v3_gsc | ml_gsc (default; again since 2026-11-23) | ml (the main net alone, 2026-12-06) | v1pv2_gsc (V1pV2 + GSC, 2026-12-06): the gate nodes and their fusion in one switch, "
                                          "exactly the mode set (aigp_launch_common.py; auto was removed 2026-11-10); none "
                                          "(detector_mode:=none; empty means the same): detector:= and gsc:= as given, e.g. for a bundle:= made for another graph. "
                                          "A run yaml's launch: detector_mode sets it when not typed"),
        DeclareLaunchArgument("probe", default_value=default_probe,
                              description="detector_mode:=ml_gsc: run the startup self-check (mode_probe, docs/runbooks/mode-probe.md) "
                                          "before the graph is built. Advisory: a failed or unrunnable check prints a WARNING and "
                                          "ml_gsc runs anyway, as set. Never changes the mode; v3 / v3_gsc / ml / v1pv2_gsc are not probed"),
        DeclareLaunchArgument("probe_strict", default_value="false",
                              description="probe:=true: a failed or unrunnable self-check aborts the launch with the reasons instead of "
                                          "warning (still never switches the mode)"),
        DeclareLaunchArgument("probe_clip", default_value="",
                              description="the self-check's canned clip (its .pose.csv beside it; tools/ros2/probe_clip.py); "
                                          "default <repo>/" + PROBE_CLIP),
        DeclareLaunchArgument("probe_camera_hz", default_value="",
                              description="the self-check's camera rate the frames are presented at (default: the bundle's "
                                          "vision.camera.fps, else 30)"),
        DeclareLaunchArgument("probe_margin", default_value="",
                              description="the self-check: the main net's p99 frame time must be <= 1000/camera_hz x this (default 0.85)"),
        DeclareLaunchArgument("probe_force", default_value="false",
                              description="the self-check: measure again even when a verdict for the same engines, clip, rate and "
                                          "power mode is cached"),
        DeclareLaunchArgument("probe_timeout_s", default_value=str(PROBE_TIMEOUT_S),
                              description="the self-check's hard timeout, engine builds included (then: could not be checked)"),
        DeclareLaunchArgument("ml_gsc_combined", default_value=default_combined,
                              description="ml_gsc only: true runs the main net and GSC in ONE process (ml_gsc_node: two CUDA streams, the "
                                          "main net's at the highest priority, GSC's cascade rule in process); false the two processes "
                                          "ml_vision_node + gsc_node (default true everywhere since 2026-11-12). The mode stays ml_gsc; "
                                          "the self-check times the form that runs, the bundle's ml_gsc_form records it"),
        DeclareLaunchArgument("gsc_green_sms", default_value="0",
                              description="diagnostics only: ml_gsc_node (ml_gsc_combined:=true) in one CUDA green context of this many SMs "
                                          "(0: off, the default; the Orin NX has 8); the self-check times it the same way. With v3_gsc "
                                          "(or gsc:=true): gsc_node's process in it. Refused for ml_gsc's two processes"),
        DeclareLaunchArgument("net_runtime", default_value="trt",
                              description="the main net's runtime: trt (the only live one; ml_detector_node refuses to start when its engine is "
                                          "missing). ort was the Python node's CPU option and is gone from the graph"),
        DeclareLaunchArgument("net_engine", default_value="",
                              description="the main net's TensorRT engine (default: beside the bundle's ONNX, models/learned/"
                                          "sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.engine since 2026-11-23)"),
        DeclareLaunchArgument("net_topk", default_value="",
                              description="the K of the main net's top-K graph (ml_detector_node's default 64, run at score_min >= 0.5). The "
                                          "recommended ONNX (2026-11-23) is a top-64 graph: any other K is refused (0 / 128 needed the full graph, "
                                          "OBSOLETE: models/learned/obsolete/). Ignored with net_engine:="),
        DeclareLaunchArgument("ml_stats", default_value="",
                              description="ml_detector_node: a JSON file of its frame count and per-stage timings, written at exit"),
        DeclareLaunchArgument("det_stats", default_value="",
                              description="the gate detector (V3 or the main net): a JSON file of its frame count and the frame "
                                          "deadline's record (stage times, frames cut / over, camera frames never seen), written at exit"),
        *v3_arguments(),
        *deadline_arguments(),
    ]


# The per-frame deadline (Neel 2026-11-17: "33.3 ms for all detector types and combinations"; docs/runbooks/use-gsc.md, "The frame
# deadline"): every stage of every mode (V3 / the main net, GSC's net, chain and publisher) finishes a frame within frame_deadline_ms
# of picking it up, so each keeps up with the 30 Hz camera and nothing queues; what can be cut is cut largest / nearest first and the
# top item is always finished. The delay is the fusion's: every row keeps its capture stamp and the ESKF applies it in the past.
# Node parameter frame_deadline_ms of vision_node, ml_vision_node, ml_gsc_node, gsc_node and the estimator (its start-up window
# check), the self-check's --frame-deadline-ms; a run yaml's launch: may set it; launch_settings records it. 0: off (the A/B arm).
FRAME_DEADLINE_MS_DEFAULT = "33.3"
FUSE_ON_ARRIVAL_DEFAULT = "true"   # 2026-11-17 A/B on 0127 / 0135 / 0200: no fix, wrong-row, gap or pose regression; primary capture -> fused 10 ms sooner


def deadline_arguments():
    return [
        DeclareLaunchArgument("frame_deadline_ms", default_value=FRAME_DEADLINE_MS_DEFAULT,
                              description="every detector stage finishes a frame within this many ms of picking it up (default 33.3, "
                                          "the 30 Hz frame; 0 off): the observe budgets are capped by it, GSC drops its far groups to "
                                          "make it, the nearest / largest always goes out; overruns are counted, never an error"),
        DeclareLaunchArgument("fuse_on_arrival", default_value=FUSE_ON_ARRIVAL_DEFAULT,
                              description="the estimator fuses each sighting frame when it arrives instead of at the next 50 Hz "
                                          "control tick (either way at its capture time, by the rewind)"),
    ]


def frame_deadline_ms(context):
    """frame_deadline_ms:= as resolved (typed, else a run yaml's launch:, else 33.3): a float >= 0, refused otherwise"""
    v = (_arg(context, "frame_deadline_ms") or FRAME_DEADLINE_MS_DEFAULT).strip()
    try:
        x = float(v)
    except ValueError:
        raise RuntimeError(f"aigp launch: frame_deadline_ms:={v}: 0 (off) or a number of ms") from None
    if not (x >= 0.0) or x != x or x == float("inf") or x > 1000.0:
        raise RuntimeError(f"aigp launch: frame_deadline_ms:={v}: 0 (off) or a number of ms up to 1000")
    return x


def fuse_on_arrival(context):
    """fuse_on_arrival:= as resolved: true or false"""
    v = (_arg(context, "fuse_on_arrival") or FUSE_ON_ARRIVAL_DEFAULT).strip().lower()
    if v not in ("true", "false", "1", "0"):
        raise RuntimeError(f"aigp launch: fuse_on_arrival:={v}: true or false")
    return v in ("true", "1")


# V3's speed switches (vision_node's parameters; docs/runbooks/fly-v3.md "V3 on the GPU"); a run yaml's `launch:` may set them and the
# bundle's launch_settings records them. v3_cuda default true since 2026-11-17 (Neel 2026-11-16: "move as much as you can to the GPU,
# its ok if its not bit perfect as long as it works"): V3's fast path, which passed the works bar on 0127 / 0135 / 0200 (no fix gained
# or lost, no new wrong row, gaps unchanged, poses within 5e-5 m); false is the exact CPU reference. The classical thread changes nothing.
V3_CUDA_DEFAULT = "true"
V3_CLASSICAL_THREAD_DEFAULT = "true"


def v3_arguments():
    return [
        DeclareLaunchArgument("v3_cuda", default_value=V3_CUDA_DEFAULT,
                              description="V3 (vision_node): its fast path (default true): the per-pixel passes and the classical lane's "
                                          "chamfer maps on the GPU (zero-copy on the Jetson), the fixed-size corner solves, run-length "
                                          "components. Needs the CUDA build and a device: without them the launch and the node refuse "
                                          "to start. false: the exact CPU reference"),
        DeclareLaunchArgument("v3_classical_thread", default_value=V3_CLASSICAL_THREAD_DEFAULT,
                              description="V3 (vision_node): the classical stage on its own thread beside v2's segmentation, corners and "
                                          "judge (default true); false: after them on the frame's thread. The same sightings either way"),
    ]


def v3_params(context):
    """vision_node's V3 switches, as resolved (typed, else a run yaml's launch:, else the default)"""
    out = {}
    for k, d in (("v3_cuda", V3_CUDA_DEFAULT), ("v3_classical_thread", V3_CLASSICAL_THREAD_DEFAULT)):
        v = (_arg(context, k) or d).strip().lower()
        if v not in ("true", "false"):
            raise RuntimeError(f"aigp launch: {k}:={v}: true or false")
        out[k] = v == "true"
    return out


def _rf():
    """seqlib/run_file.py (stdlib + PyYAML): the resolution of a run, shared with tools/ros2/bundle.py"""
    p = os.path.join(repo_dir(), "onboard")
    if p not in sys.path:
        sys.path.insert(0, p)
    from seqlib import run_file
    return run_file


def check_course(b):
    """ONE COURSE (seqlib/course.py, 2026-12-06): the bundle's estimator gates, guidance gates and spline and se3 table are all its
    course's files, by content and sha256; refused before any node starts (a bundle:= given or a recorded run's included)"""
    _rf()                                                # onboard/ on the path
    from seqlib import course
    try:
        name = course.check_bundle(b)
    except course.CourseError as e:
        raise RuntimeError(f"aigp launch: REFUSED, the run's course does not hold together: {e}") from None
    say(f"aigp launch: course {name}: the estimator's map, guidance's gates and spline and the se3 table are all its own (sha256)")
    return name


def _opt(args, name):
    """the value of start_sequence option `name` in args (the last one), or None"""
    return _rf().opt_value(args, name)


def _raw(context, k):
    try:
        return LaunchConfiguration(k).perform(context)
    except Exception:                                    # noqa: BLE001  an argument this launch does not declare
        return None


# ------------------------------------------------------------------ ONE FILE CONTROLS A FLIGHT (2026-11-12): a run yaml's `launch:`
# A profile (--profile) or run config (--run-config) named in args:= (or in a bundle:='s recorded argv) may carry `launch:`, the
# launch arguments that pick how the graph runs (onboard/seqlib/launch_keys.py LAUNCH_KEYS). Precedence, highest first: typed on
# the command line > the run config's > the profile's > this launch file's default. given_arguments() -- the FIRST action of every
# launch file -- notes which arguments were typed (ros2 launch sets them before any DeclareLaunchArgument gives a default); the
# bundle records every resolved value and its source (key `launch_settings`). No environment variable.
_GIVEN = {}          # id(context) -> the argument names typed on the command line
_LAYERS = {}         # id(context) -> {key: (value, source label)} from the run yamls


def given_arguments():
    """the first action of every launch file: which arguments the command line typed"""
    from launch.actions import OpaqueFunction

    def _capture(context):
        _GIVEN[id(context)] = set(context.launch_configurations)
        _LAYERS.pop(id(context), None)
        return []
    return [OpaqueFunction(function=_capture)]


def refuse_unknown_arguments(context, actions):
    """RuntimeError naming every argument typed on the command line that this launch file does not declare (`dry_run:=true` on the
    drone launch; ros2 launch itself ignores such an argument silently, so a teammate who types one would get a run that did not do what
    was typed). `actions`: the launch file's own list (its DeclareLaunchArgument entries name what it takes)."""
    declared = {a.name for a in actions if isinstance(a, DeclareLaunchArgument)}
    unknown = sorted(set(_GIVEN.get(id(context)) or ()) - declared)
    if unknown:
        hint = ""
        if "dry_run" in unknown or "dry-run" in unknown:
            hint = (" The drone launch is a DRY RUN unless fly:=true is typed: leave dry_run out." if "fly" in declared else
                    " This launch cannot arm a real FC.")
        raise RuntimeError(f"aigp launch: unknown launch argument(s) {', '.join(x + ':=' for x in unknown)}: not an argument of this launch "
                           f"(its arguments: {', '.join(sorted(declared))}).{hint}")


def flight_banner(bundle):
    """the drone launch's banner: DRY RUN or FLY, from the bundle the nodes read (seq.dry_run) and the bundle's `flight` (why)"""
    import json
    with open(bundle, encoding="utf-8") as f:
        b = json.load(f)
    dry = bool((b.get("seq") or {}).get("dry_run"))
    why = (b.get("flight") or {}).get("source", "")
    if dry:
        lines = ["DRY RUN: the throttle never leaves idle; the whole graph runs as in flight, the phases after the engage on their timers",
                 "props on: type fly:=true on the command line (never from a file)", why]
    else:
        lines = ["FLY -- PROPS ON: the sequence will take off when the pilot arms and gives the override", why]
    bar = "#" * 100
    say(chr(10).join([bar] + [f"#####  {x}" for x in lines if x] + [bar]))        # quiet: the console's `drone` line says it
    return dry


def _launch_keys():
    p = os.path.join(repo_dir(), "onboard")
    if p not in sys.path:
        sys.path.insert(0, p)
    from seqlib import launch_keys
    return launch_keys


def _yaml_layer(context):
    """{key: (value, source)} from the profile's and the run config's `launch:` (the run config wins)"""
    cid = id(context)
    if cid not in _LAYERS:
        lk = _launch_keys()
        bundle = _raw(context, "bundle") or ""
        if bundle:
            import json
            with open(os.path.abspath(os.path.expanduser(bundle)), encoding="utf-8") as f:
                argv = [str(x) for x in json.load(f).get("argv") or []]
        else:
            argv = shlex.split(_raw(context, "args") or "")
        out = {}
        try:
            for src, sec in lk.layers(argv, os.path.join(repo_dir(), "runs")):
                out.update({k: (v, src) for k, v in sec.items()})
        except lk.LaunchKeyError as e:
            raise RuntimeError(f"aigp launch: {e}") from None
        _LAYERS[cid] = out
    return _LAYERS[cid]


_PLAN = {}           # id(context) -> run_file.plan(): EVERY launch argument as resolved (value, source), the node parameters, the transport
_PIN = {}
_TYPED = {}          # id(context) -> {launch argument: string} typed on the command line


def _arg(context, k):
    """a launch argument as resolved: the run's plan (run_file.plan: the launch file's default, the run yamls' `launch:`, then the command
    line -- or the bundle's own record of them) once mode_and_bundle() has made it; before that, typed on the command line, else the run
    yamls' `launch:`, else the launch file's default"""
    pl = _PLAN.get(id(context))
    if pl is not None and k in pl["launch_args"]:
        return pl["launch_args"][k][0]
    v = _raw(context, k)
    if v is None:
        return ""
    given = _GIVEN.get(id(context))
    if given is not None and k not in given and k not in ("bundle", "args", "run", "override"):
        lay = _yaml_layer(context)
        if k in lay:
            return lay[k][0]
    return v


def launch_record(context):
    """the bundle's `launch_settings`: every run-yaml launch key this launch declares, its resolved value and where it came from"""
    pl = _PLAN.get(id(context))
    given = _GIVEN.get(id(context))
    if pl is None and given is None:
        return {}
    lay = _yaml_layer(context) if pl is None else {}
    out = {}
    for k in sorted(_launch_keys().LAUNCH_KEYS):
        raw = _raw(context, k)
        if raw is None:
            continue                                     # not an argument of this launch file
        if pl is not None and k in pl["launch_args"]:
            v, src = pl["launch_args"][k]
            out[k] = dict(value=v, source=src)
        elif k in given:
            out[k] = dict(value=raw, source="command line")
        elif k in lay:
            out[k] = dict(value=lay[k][0], source=lay[k][1])
        else:
            out[k] = dict(value=raw, source="launch default")
    return out


def detector_mode(context, detector_default="cpp"):
    """(detector, gsc, mode or None): detector_mode:= resolved against detector:= / gsc:= (refused when they disagree)."""
    mode = _arg(context, "detector_mode").strip()
    det = _arg(context, "detector").strip()
    gsc_arg = _arg(context, "gsc").strip().lower() in ("1", "true", "yes")
    if not mode or mode == NO_MODE:
        return det or detector_default, gsc_arg, None
    if mode == AUTO:
        raise RuntimeError("aigp launch: detector_mode:=auto was removed 2026-11-10: the mode is never switched, the mode that is set is "
                           "the mode that runs. Give detector_mode:= v3 | v3_gsc | ml_gsc | ml | v1pv2_gsc | none (probe:=true runs an advisory ml_gsc self-check)")
    if mode not in _rf().DETECTOR_MODES:
        raise RuntimeError(f"aigp launch: detector_mode:={mode}: one of {sorted(_rf().DETECTOR_MODES)}")
    m = _rf().DETECTOR_MODES[mode]
    if det and det != detector_default and det != m["detector"]:
        raise RuntimeError(f"aigp launch: detector_mode:={mode} runs detector {m['detector']}, not detector:={det}")
    if gsc_arg and not m["gsc"]:
        raise RuntimeError(f"aigp launch: detector_mode:={mode} has no GSC; gsc:=true says otherwise")
    return m["detector"], m["gsc"], mode


def check_bundle_mode(bundle, mode):
    """a bundle:= given with detector_mode:=: refused when it was made for another mode"""
    import json
    b = json.load(open(bundle, encoding="utf-8"))
    argv = [str(x) for x in b.get("argv") or []]
    for name, want in _rf().DETECTOR_MODES[mode]["opts"]:
        if name == "--run-config" or want is None:     # a switch: the parser already refused a bundle that contradicts it
            continue
        got = _opt(argv, name)
        if got is None and name == "--gate-map-preset":
            got = "none"
        if got is None and name == "--gate-detector":
            got = str(((b.get("vision") or {}).get("detector") or {}).get("mode"))
        if got != want:
            raise RuntimeError(f"aigp launch: detector_mode:={mode} needs a bundle made with {name} {want}; {bundle} has "
                               f"{name} {got} (make it with the mode's options, or give args:= / run:= instead of bundle:=)")


# the run's directory of files for this launch: the bundle (and its copies), the plan, resolved_run.json. The logger copies the bundle and
# resolved_run.json from the bundle's directory into every run it opens
_RUNDIR = {}


def run_dir():
    if "d" not in _RUNDIR:
        _RUNDIR["d"] = tempfile.mkdtemp(prefix="aigp_run_")
    return _RUNDIR["d"]


def _run_file(context):
    """run:= when it names a run file. replay.launch.py's run:= is the recorded run's DIRECTORY (flight.aigplog, camera.mkv), and a
    directory is never a run file: that launch then plans from args:= / bundle:= as before the run file existed"""
    run = _raw(context, "run")
    if run and os.path.isdir(os.path.expanduser(run)):
        return None
    return run


def _given_bundle(context):
    """(path of the bundle given, how) or (None, None): bundle:=FILE, or run:=<a resolved_run.json> (its bundle, written out whole)"""
    path = _raw(context, "bundle")
    run = _run_file(context)
    if path and run:
        raise RuntimeError("aigp launch: give run:= or bundle:=, not both")
    if path:
        return os.path.abspath(os.path.expanduser(path)), "bundle:="
    if run and run.endswith(".json"):
        rf = _rf()
        try:
            b = rf.load_resolved(os.path.abspath(os.path.expanduser(run)))
        except (OSError, ValueError) as e:
            raise RuntimeError(f"aigp launch: run:={run}: {e}") from None
        return _write_json(b, os.path.join(run_dir(), "bundle_from_resolved_run.json")), "run:= (a resolved_run.json)"
    return None, None


def _write_json(obj, path):
    import json
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    return path


def make_plan(context, default_drone="", launch="other"):
    """the run's plan (run_file.plan), made once per launch: from run:=FILE, bundle:=FILE or args:=; the arguments typed on the command
    line (the first action of the launch noted them) and override:= are its overrides. Stored, so every _arg() reads it"""
    cid = id(context)
    if cid in _PLAN:
        return _PLAN[cid]
    rf = _rf()
    given = _GIVEN.get(cid) or set()
    # sorted: `given` is a set, and its order (the order of the bundle's `overrides`, so bundle_sha256) differed from launch to launch
    typed = {k: _raw(context, k) for k in sorted(given) if k in rf.LAUNCH_DEFAULTS and _raw(context, k) is not None}
    # the launch file's declared defaults (what its arguments hold when nothing was typed; run_file.LAUNCH_DEFAULTS is the same table: tested)
    declared = {k: _raw(context, k) for k in rf.LAUNCH_DEFAULTS if k not in typed and _raw(context, k) is not None}
    over = [x.strip() for x in (_raw(context, "override") or "").split(";") if x.strip()]
    bundle_in, _ = _given_bundle(context)
    run_file = _run_file(context)
    if (bundle_in or run_file) and (_raw(context, "args") or "").strip():
        # never ignore a setting silently: with run:= / bundle:= the file decides, and args:= would be dropped
        raise RuntimeError("aigp launch: args:= cannot be combined with run:= or bundle:= (it would be ignored). Put those options in "
                           "the run file, or pass override:=\"node.param=value\" / a typed launch argument, which are recorded")
    try:
        if bundle_in:
            import json
            with open(bundle_in, encoding="utf-8") as f:
                pl = rf.plan(launch=launch, bundle=json.load(f), typed=typed, override=over, declared=declared)
        elif run_file:
            pl = rf.plan(launch=launch, run=run_file, typed=typed, override=over, declared=declared)
        else:
            pl = rf.plan(launch=launch, args=_arg(context, "args"), typed=typed, override=over, default_drone=default_drone, declared=declared)
    except rf.RunFileError as e:
        raise RuntimeError(f"aigp launch: {e}") from None
    _PLAN[cid] = pl
    _TYPED[cid] = typed
    _PIN[cid] = context                                  # keeps the context alive: its id is the key, and a freed one's id is reused
    return pl


def bundle_path(context, default_drone="", mode=None, launch="other"):
    """The bundle's path: made from the plan (run:= / args:= : tools/ros2/bundle.py --plan), or bundle:= / run:=<resolved_run.json>
    with the plan's resolution (the typed arguments, the overrides) written into a copy. `mode` (detector_mode): a given bundle is
    checked against it (it was made for another mode: refused)."""
    pl = make_plan(context, default_drone, launch)
    given, _how = _given_bundle(context)
    if given:
        if mode:
            check_bundle_mode(given, mode)
        import json
        with open(given, encoding="utf-8") as f:
            b = json.load(f)
        b.update(_rf().sections_for_bundle(pl))
        _rf().apply_flight(b, pl)                        # the drone launch: DRY unless fly:=true typed NOW (a record never carries it)
        return _write_json(b, os.path.join(run_dir(), "bundle.json"))
    return _make_bundle(pl)


def _plan_json(pl):
    return {k: ({a: list(b) for a, b in v.items()} if k == "launch_args" else v) for k, v in pl.items()}


def _make_bundle(pl):
    """tools/ros2/bundle.py's file for this plan (in the run's directory)"""
    d = run_dir()
    plan_file = _write_json(_plan_json(pl), os.path.join(d, "plan.json"))
    path = os.path.join(d, "bundle.json")
    repo = repo_dir()
    subprocess.run(["python3", "-s", os.path.join(repo, "tools", "ros2", "bundle.py"), "--plan", plan_file, "--out", path],
                   check=True, cwd=repo, stdout=subprocess.DEVNULL if _QUIET else None)      # its one line: "bundle: FILE ..."
    return path


# ------------------------------------------------------------------------------- the startup self-check (mode_probe), advisory
PROBE_CLIP = "models/probe/probe_clip.mkv"          # the board's canned clip (models/ is deployed, not committed); probe_clip:= another
PROBE_TIMEOUT_S = 120.0
PROBE_GRACE_S = 30.0                                 # past the probe's own timeout: the launch kills it and reports "could not be checked"


def _truthy(s):
    return str(s).strip().lower() in ("1", "true", "yes")


def v3_gpu_info(want, exe=None, timeout_s=30.0):
    """this build's and machine's V3 GPU facts (mode_probe --v3-gpu-info, gv2::v3_gpu_info_json): a dict with v3_gpu_built,
    cuda_device, v3_cuda_active, status, error; with `error` alone (and v3_gpu_built None) when the probe cannot answer"""
    import json
    if not exe:
        try:
            exe = _probe_exe()
        except Exception as e:                           # no aigp_nodes package to find it in (not a built workspace)
            exe = f"(aigp_nodes not found: {e})"
    if not os.access(exe, os.X_OK):
        return dict(v3_gpu_built=None, cuda_device=None, v3_cuda=want, v3_cuda_active=False,
                    error=f"no mode_probe at {exe} to ask whether V3's GPU stages were built")
    try:
        p = subprocess.run([exe, "--v3-gpu-info", "1", "--v3-cuda", "1" if want else "0"], capture_output=True, text=True,
                           timeout=timeout_s, cwd=repo_dir())
        v = json.loads(p.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as e:
        return dict(v3_gpu_built=None, cuda_device=None, v3_cuda=want, v3_cuda_active=False,
                    error=f"mode_probe --v3-gpu-info gave no answer: {e}")
    return v if isinstance(v, dict) else dict(v3_gpu_built=None, cuda_device=None, v3_cuda=want, v3_cuda_active=False,
                                              error="mode_probe --v3-gpu-info: not a JSON object")


def v3_gpu_check(context, info=None):
    """V3 runs (detector cpp): v3_cuda:=true runs its GPU stages or the launch aborts (Neel 2026-11-17: "Can it instead fail if it
    can't find the cuda?"), never a silent CPU run. Returns the launch_settings entries v3_gpu_built and v3_cuda_active (and prints
    them); raises RuntimeError with the reason when v3_cuda:=true cannot run on the GPU. `info` (tests): v3_gpu_info's stand-in."""
    want = v3_params(context)["v3_cuda"]
    v = dict(info(want) if info else v3_gpu_info(want))
    built = v.get("v3_gpu_built")
    active = bool(want and built and v.get("cuda_device") and not v.get("error"))
    if want and not active:
        raise RuntimeError("aigp launch: v3_cuda:=true but V3's GPU stages cannot run here: " + str(v.get("error") or v.get("status") or
                           "no reason given") + " (never run on the CPU instead; rebuild with CUDA, fix the device, or v3_cuda:=false)")
    src = "mode_probe --v3-gpu-info"
    e = _lr().entry
    out = {"v3_gpu_built": dict(e("unknown" if built is None else ("yes" if built else "no"), src),
                                status=v.get("status") or v.get("error") or ""),
           "v3_cuda_active": e("yes" if active else "no", src + " (v3_cuda:=%s)" % ("true" if want else "false")),
           # V3's pool (WorkPool::auto_threads, Neel 2026-11-17: whatever the machine is), as resolved on this machine; a bundle's
           # own `threads` overrides it (vision_node logs the count it runs with)
           "v3_threads": dict(e(str(v.get("v3_threads_auto", "unknown")), src),
                              rule=f"auto: min(4, hardware threads - 2); {v.get('hardware_concurrency', '?')} hardware threads")}
    say(f"[aigp launch] V3 GPU built: {out['v3_gpu_built']['value']}; v3_cuda active: {out['v3_cuda_active']['value']}; "
        f"V3 pool threads {out['v3_threads']['value']} ({out['v3_threads']['rule']})"
        + (f" ({v.get('status')})" if v.get("status") else ""))
    return out


def _note_probe(bundle, verdict, copy=False):
    """the verdict in the bundle (key `mode_probe`): the logger copies the bundle into every run, so each run's bundle.json says
    what the self-check measured. copy: a bundle:= given is not touched; a copy of it gets the key."""
    return _note_key(bundle, "mode_probe", verdict, copy)


def _with_mode_opts(args, mode, who=None):
    return _rf().with_mode_opts(args, mode, who)


def _note_key(bundle, key, value, copy=False):
    """bundle[key] = value (copy: in a copy of the bundle, whose path is returned)"""
    import json
    with open(bundle, encoding="utf-8") as f:
        b = json.load(f)
    b[key] = value
    path = bundle
    if copy:
        fd, path = tempfile.mkstemp(prefix="bundle_", suffix=".json", dir=run_dir())
        os.close(fd)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(b, f, indent=1)
        f.write("\n")
    return path


def _probe_exe():
    from ament_index_python.packages import get_package_prefix
    return os.path.join(get_package_prefix("aigp_nodes"), "lib", "aigp_nodes", "mode_probe")


def _unrunnable(why, **extra):
    """the self-check could not run (no binary, no clip, a crash, a timeout, no verdict): no pass, no fail, and no mode change"""
    return dict(choice=None, reasons=[why], probe_failed=True, **extra)


def run_probe(context, bundle, exe=None):
    """mode_probe on the ml_gsc bundle, synchronously, bounded: its verdict (a dict). The verdict's `choice` is the C++ probe's
    pass/fail in its old words (ml_gsc: every check passed, v3_gsc: one failed); the launch reads it only as pass/fail. Never raises:
    a missing probe, a missing clip, a crash, an unreadable verdict or the launch's own timeout (probe_timeout_s + PROBE_GRACE_S)
    is an _unrunnable() verdict (probe_failed True) with the reason."""
    import json
    import signal
    exe = exe or _probe_exe()
    repo = repo_dir()
    try:
        timeout_s = float(_arg(context, "probe_timeout_s") or PROBE_TIMEOUT_S)
    except ValueError:
        return _unrunnable(f"probe_timeout_s:={_arg(context, 'probe_timeout_s')} is not a number")
    clip = os.path.expanduser(_arg(context, "probe_clip") or PROBE_CLIP)
    if not os.path.isabs(clip):
        clip = os.path.join(repo, clip)
    fd, vpath = tempfile.mkstemp(prefix="aigp_mode_probe_", suffix=".json")
    os.close(fd)
    os.unlink(vpath)
    cmd = [exe, "--bundle", bundle, "--repo", repo, "--clip", clip, "--timeout-s", "%g" % timeout_s, "--verdict", vpath,
           "--form", "one" if combined(context) else "two", "--require-node-params", "1"]
    # the self-check times the flying configuration: gsc_max_hz / gsc_threads / gsc_fp16 / ... are the bundle's node_params, read by
    # mode_probe itself (a bundle without them is refused there); the options below repeat the launch's resolved values
    if _green_sms(context) > 0:
        cmd += ["--gsc-green-sms", str(_green_sms(context))]
    sw = solver_switches(context)
    cmd += ["--gsc-fast-solve1", "1" if sw["gsc_fast_solve1"] else "0", "--gsc-fast-ncand", str(sw["gsc_fast_ncand"])]
    cmd += ["--cuda-graph", "1" if cuda_graph(context) else "0"]
    cmd += ["--frame-deadline-ms", "%g" % frame_deadline_ms(context)]
    for arg_name, opt in (("probe_camera_hz", "--camera-hz"), ("probe_margin", "--margin"), ("net_engine", "--net-engine"),
                          ("net_topk", "--net-topk"), ("gsc_cam", "--gsc-cam")):
        if _arg(context, arg_name):
            cmd += [opt, _arg(context, arg_name)]
    for k, v in gsc_net_files(context).items():          # the self-check times the GSC net that runs
        cmd += ["--" + k.replace("_", "-"), v]
    if _truthy(_arg(context, "probe_force")):
        cmd += ["--force", "1"]
    if not os.access(exe, os.X_OK):
        return _unrunnable(f"no probe at {exe} (aigp_nodes built without TensorRT / nvcc?)")
    say(f"[aigp launch] self-check: timing ml_gsc on {clip} (mode_probe, at most {timeout_s:g} s) ...")
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=repo)
    except OSError as e:
        return _unrunnable(f"cannot run {exe}: {e}")
    try:
        out, err = p.communicate(timeout=timeout_s + PROBE_GRACE_S)
    except subprocess.TimeoutExpired:
        p.send_signal(signal.SIGTERM)               # the probe kills its children and removes its scratch, then exits
        try:
            out, err = p.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:
            p.kill()                                # its children die with it (PR_SET_PDEATHSIG)
            out, err = p.communicate()
        return _unrunnable(f"the probe did not finish within {timeout_s + PROBE_GRACE_S:g} s: killed", stderr=(err or "")[-600:])
    v = None
    for src in (vpath, None):
        try:
            if src:
                with open(src, encoding="utf-8") as f:
                    v = json.load(f)
            else:
                v = json.loads(out)
            break
        except (OSError, ValueError):
            v = None
    try:
        os.unlink(vpath)
    except OSError:
        pass
    if not isinstance(v, dict) or v.get("choice") not in ("ml_gsc", "v3_gsc"):
        return _unrunnable(f"the probe gave no verdict (exit {p.returncode})", stderr=(err or "")[-600:])
    if v["choice"] == "v3_gsc" and not v.get("reasons"):
        v = dict(v, reasons=["a check failed (the probe gave no reason)"])
    return v


def _banner(outcome, reasons, verdict_file=""):
    head = ("SELF-CHECK FAILED: ml_gsc may NOT keep up on this machine" if outcome == "fail"
            else "SELF-CHECK COULD NOT RUN: ml_gsc was NOT checked on this machine")
    bar = "!" * 100
    lines = [bar, f"!! WARNING  {head}", "!!"]
    lines += [f"!!   - {r}" for r in reasons] or ["!!   - (no reason given)"]
    if verdict_file:
        lines.append(f"!!   verdict: {verdict_file}")
    lines += ["!!", "!! Running ml_gsc ANYWAY, as set (detector_mode:=ml_gsc): the self-check never changes the mode.",
              "!! Frames may be dropped or late. Add probe_strict:=true to abort the launch instead; probe:=false to skip the check.", bar]
    return "\n".join(lines)


def _cached_label(v):
    """The banner label (cached, age 3 h 12 min) for a verdict taken from mode_probe's cache (a PASS only: a FAIL is never cached, because the cache key
    does not hold the machine's load), else "". The age is the entry's, from mode_probe's cached_age_s; unknown when the clock stepped back."""
    if not v.get("cached"):
        return ""
    age = v.get("cached_age_s")
    if not isinstance(age, (int, float)) or age < 0:
        return " (cached, age unknown)"
    age = int(age)
    h, m = divmod(age // 60, 60)
    return " (cached, age " + (f"{h} h {m} min" if h else (f"{m} min" if m else f"{age} s")) + ")"


def self_check(context, bundle, copy=False, probe=None):
    """The advisory self-check of detector_mode:=ml_gsc (probe:=true): mode_probe times ml_gsc and the launch reports pass, fail or
    could-not-run. It NEVER changes the mode: a fail or an unrunnable check is a loud multi-line warning on the console and ml_gsc
    runs as set; probe_strict:=true makes it a RuntimeError (the launch aborts with the reasons) instead. The verdict is written in
    the bundle (`mode_probe`, plus advisory and mode_run). Returns (bundle path, outcome: pass | fail | unrunnable). `probe`
    (tests): run_probe's stand-in."""
    probe = probe or run_probe
    v = dict(probe(context, bundle))
    if v.get("probe_failed") or v.get("choice") not in ("ml_gsc", "v3_gsc"):
        outcome = "unrunnable"
    else:
        outcome = "pass" if v["choice"] == "ml_gsc" else "fail"
    v.update(advisory=True, mode_run="ml_gsc", outcome=outcome, strict=_truthy(_arg(context, "probe_strict")),
             form_run="one process (ml_gsc_node)" if combined(context) else "two processes (ml_vision_node + gsc_node)",
             form_timed=((v.get("inputs") or {}).get("form") if isinstance(v.get("inputs"), dict) else None),
             gsc_green_sms=_green_sms(context))
    reasons = [str(r) for r in v.get("reasons") or []]
    where = v.get("verdict_file") or ""
    if outcome != "pass" and v["strict"]:
        raise RuntimeError("aigp launch: probe_strict:=true: the ml_gsc self-check " +
                           ("failed" if outcome == "fail" else "could not run") + ": " + "; ".join(reasons or ["no reason given"]) +
                           (f" [verdict {where}]" if where else "") + " (the mode is never switched; fix it, or run without probe_strict)")
    path = _note_probe(bundle, v, copy=copy)
    if outcome == "pass":
        say(f"[aigp launch] self-check passed: ml_gsc keeps up{_cached_label(v)}"
            + (f", timed as {v['form_timed']}" if v.get("form_timed") else "")
            + (f" [verdict {where}]" if where else ""))
    else:
        alert(_banner(outcome, reasons, where),
              ("self-check failed, ML + GSC may not keep up: " if outcome == "fail" else "self-check could not run: ")
              + ("; ".join(reasons) or "no reason given"))
    return path, outcome


def mode_and_bundle(context, default_drone="", detector_default="cpp", probe=None, v3_info=None, launch="other"):
    """(detector, gsc, mode, bundle): detector_mode() and bundle_path() in one call. The mode is exactly the one set. With
    detector_mode:=ml_gsc and probe:=true the advisory self-check runs here, synchronously, before any node is made (self_check).
    The run is resolved FIRST (make_plan): every launch argument, node parameter and the transport, with its source -- the arguments
    below, and the nodes, read it from the plan / the bundle, never from a default in this file or in a node. `launch`: the launch
    file's name ("drone": its argument defaults, run_file.LAUNCH_FILE_DEFAULTS)."""
    import json
    make_plan(context, default_drone, launch)
    detector, gsc, mode = detector_mode(context, detector_default)
    if mode == "ml_gsc" and _green_sms(context) > 0 and not combined(context):
        raise RuntimeError("aigp launch: gsc_green_sms:= is ml_gsc_node's (ml_gsc_combined:=true); the two processes take no green context")
    bundle = bundle_path(context, default_drone=default_drone, mode=mode, launch=launch)
    with open(bundle, encoding="utf-8") as f:
        base = json.load(f)                              # the bundle as the plan made it: resolved_run.json's, before the launch's own facts
    if launch == "drone":                                # the one launch that can arm a real FC (a bundle.py-made bundle is checked there too)
        check_course(base)
        if _QUIET:                                       # the target lap, the drone, the camera, the detector: before the self-check's minute
            import quiet_console
            print("\n".join(quiet_console.summary(base)), flush=True)
    if mode == "ml_gsc" and _truthy(_arg(context, "probe")):
        bundle, _ = self_check(context, bundle, copy=False, probe=probe)
    if mode == "ml_gsc":                                 # which form runs, in the bundle every run copies
        bundle = _note_key(bundle, "ml_gsc_form", form_record(context), copy=False)
        f = form_record(context)
        say(f"[aigp launch] ml_gsc runs as {f['form_run']}" + (f", green context {f['gsc_green_sms']} SMs" if f["gsc_green_sms"] else ""))
    rec = launch_record(context)
    args = dict(rec)                                     # the launch arguments alone (the "from the run yaml" line below)
    rec.update(model_record(context, bundle, detector, gsc))     # every model / engine file this graph loads: path, source, sha256
    if gsc:
        gsc_obsolete_warning(context)                    # E2 L FP16 chosen by gsc_onnx:= / gsc_engine:=: runs, loudly
    rec.update(machine_record())                         # the power mode and the GPU clock at launch (read only), beside what the run ran with
    rec.update(code_and_build_record(context, detector, gsc, mode))   # the commit and diff, the nodes' binaries, the graph that runs, the system
    if detector == "cpp":                                # V3 runs: v3_cuda:=true on the GPU or no launch; the facts in launch_settings
        rec.update(v3_gpu_check(context, info=v3_info))
    if rec:                                              # every launch choice as resolved, and where it came from
        bundle = _note_key(bundle, "launch_settings", _lr().merge(_bundle_launch_settings(bundle), rec), copy=False)
        ya = {k: v for k, v in args.items() if v["source"] not in ("command line", "launch default")}
        say(f"[aigp launch] detector_mode {mode or '(none)'} ({rec.get('detector_mode', {}).get('source', 'launch default')})"
            + (f"; from the run yaml: " + ", ".join(f"{k}={v['value']} ({v['source']})" for k, v in ya.items()) if ya else ""))
    write_resolved_run(bundle, base)
    return detector, gsc, mode, bundle


def _first_line(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.readline().strip()
    except OSError:
        return ""


def machine_record():
    """launch_settings entries for the machine's power mode, GPU clock and cores AT LAUNCH (2026-11-20; READ ONLY: nothing is set, no
    power mode or clock is touched): nvpmodel's mode (its status file, else `nvpmodel -q`), the GPU's devfreq cur / min / max, the cores
    online and the hardware threads. Empty values off a Jetson (mode_probe reads the same files into its verdict)."""
    import glob
    e = _lr().entry
    mode = _first_line("/var/lib/nvpmodel/status")
    if not mode:
        for exe in ("/usr/sbin/nvpmodel", "/usr/bin/nvpmodel"):
            if os.access(exe, os.X_OK):
                try:
                    mode = " ".join(subprocess.run([exe, "-q"], capture_output=True, text=True, timeout=3.0).stdout.split())
                except (OSError, subprocess.SubprocessError):
                    mode = ""
                break
    freq = []
    for pat in ("/sys/class/devfreq/*gpu*", "/sys/class/devfreq/*ga10b*", "/sys/class/devfreq/*gv11b*"):
        for d in sorted(glob.glob(pat)):
            t = f"{os.path.basename(d)}: cur {_first_line(d + '/cur_freq')} min {_first_line(d + '/min_freq')} max {_first_line(d + '/max_freq')}"
            if t not in freq:
                freq.append(t)
    src = "read at launch (read only; nothing is changed)"
    return {"machine_power_mode": e(mode or "n/a (not a Jetson)", src + ": /var/lib/nvpmodel/status or nvpmodel -q"),
            "machine_gpu_clock": e("; ".join(freq) or "n/a (no devfreq node)", src + ": /sys/class/devfreq"),
            "machine_cores": e(f"{os.cpu_count()} hardware threads; online: {_first_line('/sys/devices/system/cpu/online') or 'n/a'}", src)}


def gate_executables(detector, gsc, one):
    """the gate path's executables, as gate_nodes() starts them"""
    if detector == "learned":
        return ["ml_gsc_node"] if (one and gsc) else ["ml_vision_node"] + (["gsc_node"] if gsc else [])
    return ["vision_node"] + (["gsc_node"] if gsc else [])


def code_and_build_record(context, detector, gsc, mode):
    """launch_settings entries (read only) for WHAT RAN, beyond the settings: `code` (git commit, tree, branch, the diff's sha256, changed
    and untracked files, the built flight_client modules), `build` (the workspace's executables and their sha256, the repository the
    workspace was built from), `gate_graph` (the detector, whether GSC runs and the executables of the gate path: the launch arguments
    `detector` / `gsc` read empty / false under a detector mode that sets them), `system` (L4T, kernel, Python, TensorRT libraries)"""
    lr = _lr()
    e = lr.entry
    out = {"code": e(lr.code_record(repo_dir()), "git at launch (read only): the repository the launch resolved the run from")}
    try:
        libdir, why = os.path.join(_pkg_prefix(), "lib", "aigp_nodes"), None
    except Exception as ex:   # noqa: BLE001 -- no ament index (a test without ROS): say so in the record, never a silent blank
        libdir, why = None, f"{ex.__class__.__name__}: {ex}"
    out["build"] = e(dict(repo_built_from=repo_dir(), libdir=libdir, binaries=lr.binaries(libdir) if libdir else {}, error=why),
                     "sha256 of each executable of the built workspace; `repo_built_from` is aigp_nodes' repo_path.txt (the build does not record its commit)")
    one = combined(context) and detector == "learned" and gsc
    out["gate_graph"] = e(dict(detector_mode=mode or "none", detector=detector, gsc=bool(gsc), gate_executables=gate_executables(detector, gsc, one),
                               stack_executables=["fc_link_node (or log_replay_node: bench_replay)", "estimator_node", "guidance_node",
                                                  "sequencer_node", "logger_node"]),
                          f"detector_mode {mode or 'none'} (run_file.DETECTOR_MODES) as gate_nodes() starts it")
    out["system"] = e(lr.system_facts(), "read at launch (read only)")
    return out


def _pkg_prefix():
    from ament_index_python.packages import get_package_prefix
    return get_package_prefix("aigp_nodes")


def write_resolved_run(bundle, base=None):
    """resolved_run.json beside the bundle (and printed): the bundle as the plan made it, plus `facts`: every key the launch added or
    changed since (the models' hashes, the self-check's verdict, the process layout, V3's GPU facts, the machine's power mode and GPU
    clock). The logger copies it into the run; run:=<it> launches the same run again"""
    import json
    rf = _rf()
    with open(bundle, encoding="utf-8") as f:
        final = json.load(f)
    if base is None:
        base = final
    facts = {k: v for k, v in final.items() if base.get(k) != v}
    path = os.path.join(os.path.dirname(os.path.abspath(bundle)), "resolved_run.json")
    _write_json(rf.resolved_run(base, facts), path)
    if bundle_log_level(bundle) in ("debug", "info"):
        say("[aigp launch] RESOLVED RUN (written to " + path + "; every run's folder gets it as resolved_run.json):\n" + rf.summary(base))
    else:                                                # log_level warn (the default since 2026-12-08): the table only in the file
        say("[aigp launch] resolved run written to " + path + " (every run's folder gets it as resolved_run.json; log_level:=info "
            "prints the settings here; tools/ros2/bundle.py --run FILE --print shows them without launching)")
    return path


def _lr():
    p = os.path.join(repo_dir(), "onboard")
    if p not in sys.path:
        sys.path.insert(0, p)
    from seqlib import launch_record
    return launch_record


def _bundle_launch_settings(bundle):
    """the resolved facts bundle.py wrote into the bundle's launch_settings (the drone, the calibration, the FC dump, the port), or {}"""
    import json
    with open(bundle, encoding="utf-8") as f:
        return json.load(f).get("launch_settings") or {}


def file_record(path, source):
    """a launch_settings entry for a file (path, source, sha256), or for none (path None)"""
    lr = _lr()
    return lr.file_entry(path, source) if path else lr.entry(None, source)


def lr_entry(value, source):
    return _lr().entry(value, source)


def note_launch_setting(context, bundle, key, value):
    """bundle's launch_settings[key] = value; a bundle:= given is not touched (a copy gets it). Returns the bundle path to use from here"""
    given = _arg(context, "bundle")
    given = os.path.abspath(os.path.expanduser(given)) if given else None
    ls = dict(_bundle_launch_settings(bundle))
    ls[key] = value
    return _note_key(bundle, "launch_settings", ls, copy=bundle == given)


def model_record(context, bundle, detector, gsc):
    """launch_settings entries for every model / engine file the graph loads (path, how it was chosen, sha256): the main net's engine
    (the same choice native ml_setup.hpp engine_path makes) and its aux head, GSC's ONNX / engine and calibration"""
    import json
    with open(bundle, encoding="utf-8") as f:
        b = json.load(f)
    one = combined(context) and detector == "learned" and gsc
    net = gsc_net_files(context, one) if gsc else {}
    gsc_files = dict(onnx=net.get("gsc_onnx"), engine=net.get("gsc_engine"),
                     source="gsc_onnx:= / gsc_engine:=" if (_arg(context, "gsc_onnx") or _arg(context, "gsc_engine"))
                     else "GSC default (qb INT8)")
    return _lr().models(b, repo_dir(), net_engine=_arg(context, "net_engine") or "", net_topk=_arg(context, "net_topk") or None,
                        gsc=gsc_files, learned=detector == "learned", gsc_on=bool(gsc))


# The drone launch refuses to start with an engine file missing (a node would build it at start-up, in the first seconds of the run, or
# refuse mid-launch): the exact build commands are tools/preflight_day_one.py's. A separate commit (2026-11-20) so it can be dropped.
ENGINE_BUILD_COMMANDS = {
    "model.main_net_engine": "python3 onboard/net_engine.py build models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx --decode rtmo_dcc_cpu",   # the ML main net since 2026-11-23
    "model.gsc_engine": "python3 onboard/net_engine.py build models/learned/gsc_e2l_640x384.qb_int8.onnx --out models/learned/gsc_e2l_640x384.qb_int8.int8.engine "
                        "--precision int8 --decode none",
}


def refuse_missing_engines(bundle):
    """raise when the launch record names an engine file that is not there, printing the build command (the preflight's text)"""
    import json
    with open(bundle, encoding="utf-8") as f:
        ls = json.load(f).get("launch_settings") or {}
    lines = []
    for k in ("model.main_net_engine", "model.gsc_engine"):
        e = ls.get(k)
        if e and e.get("missing"):
            lines.append(f"  {k}: {e.get('value')} is not there; build it with:  {ENGINE_BUILD_COMMANDS[k]}")
    if lines:
        raise RuntimeError("aigp launch: a TensorRT engine is missing, refusing to start (an engine belongs to one TensorRT version and GPU, build it on this machine):\n"
                           + "\n".join(lines))


def betaflight_arguments():
    """fc:=betaflight's arguments (sim.launch.py, gazebo.launch.py): a real Betaflight's SITL build
    flies the plant (native/sim/bf_sitl.hpp, tools/betaflight/)."""
    return [
        DeclareLaunchArgument("fc", default_value="model",
                              description="model: sim_node's hand-written FC; betaflight: a real Betaflight SITL flies the plant"),
        DeclareLaunchArgument("sitl", default_value="~/betaflight-4.4.3/obj/main/betaflight_SITL.elf",
                              description="fc:=betaflight: the SITL build (tools/betaflight/build_sitl.sh)"),
        DeclareLaunchArgument("sitl_dir", default_value="",
                              description="fc:=betaflight: the directory tools/betaflight/sitl_setup.py configured (eeprom.bin)"),
        DeclareLaunchArgument("plant_file", default_value="",
                              description="fc:=betaflight: the first-principles plant and its sensors (tools/ros2/plant/<drone>_plant.yaml); "
                                          "empty: the quadcopter of the bundle's sim.plant"),
        DeclareLaunchArgument("sitl_uart", default_value="2",
                              description="fc:=betaflight: the SITL UART the stack's MSP link uses (TCP 5760 + n; Gollum: MSP on UART2)"),
    ]


def sitl_msp_port(context):
    return "tcp:127.0.0.1:%d" % (5760 + int(LaunchConfiguration("sitl_uart").perform(context)))


def betaflight_sitl(context):
    """The SITL process, in its configured directory. It dies with the launch."""
    elf = os.path.expanduser(LaunchConfiguration("sitl").perform(context))
    work = os.path.expanduser(LaunchConfiguration("sitl_dir").perform(context))
    if not work:
        raise RuntimeError("fc:=betaflight needs sitl_dir:=DIR, configured by tools/betaflight/sitl_setup.py")
    if not os.path.isfile(os.path.join(work, "eeprom.bin")):
        raise RuntimeError(f"fc:=betaflight: {work} has no eeprom.bin (tools/betaflight/sitl_setup.py --work {work})")
    if not os.access(elf, os.X_OK):
        raise RuntimeError(f"fc:=betaflight: no SITL at {elf} (tools/betaflight/build_sitl.sh)")
    return [ExecuteProcess(cmd=[elf], cwd=work, output="log", name="betaflight_sitl")]


def combined(context):
    """ml_gsc_combined:=true: ml_gsc as ONE process (ml_gsc_node) instead of ml_vision_node + gsc_node"""
    return _truthy(_arg(context, "ml_gsc_combined"))


def _green_sms(context):
    """gsc_green_sms:= (diagnostics): the green context's SM count (ml_gsc_node's whole process; gsc_node's with v3_gsc), 0 off"""
    v = (_arg(context, "gsc_green_sms") or "0").strip()
    try:
        n = int(v)
    except ValueError:
        raise RuntimeError(f"aigp launch: gsc_green_sms:={v}: 0 (off) or an SM count") from None
    if n < 0:
        raise RuntimeError(f"aigp launch: gsc_green_sms:={v}: 0 (off) or an SM count")
    return n


def cuda_graph(context):
    """cuda_graph:= (default true): both nets' launches replayed as one captured CUDA graph (ml_detector_node's TrtRunner, gsc_node's
    GscNetGpu); false: one launch per kernel. The same kernels on the same buffers, so the rows are bit-identical either way."""
    v = (_arg(context, "cuda_graph") or "true").strip().lower()
    if v not in ("true", "false", "1", "0"):
        raise RuntimeError(f"aigp launch: cuda_graph:={v}: true or false")
    return v in ("true", "1")


def solver_switches(context):
    """gsc_fast_solve1:= / gsc_fast_ncand:= (GSC solver opt-ins, default off): gsc_node's / ml_gsc_node's parameters"""
    v1 = (_arg(context, "gsc_fast_solve1") or "false").strip().lower()
    if v1 not in ("true", "false", "1", "0"):
        raise RuntimeError(f"aigp launch: gsc_fast_solve1:={v1}: true or false")
    try:
        nc = int((_arg(context, "gsc_fast_ncand") or "0").strip())
    except ValueError:
        raise RuntimeError(f"aigp launch: gsc_fast_ncand:={_arg(context, 'gsc_fast_ncand')}: 0 (off) or a cap >= 1") from None
    if nc < 0:
        raise RuntimeError(f"aigp launch: gsc_fast_ncand:={nc}: 0 (off) or a cap >= 1")
    return dict(gsc_fast_solve1=v1 in ("true", "1"), gsc_fast_ncand=nc)


# GSC's net in EVERY form (Neel 2026-11-12: "Int8 GSC is fine if it's performance is nearly equivalent"; 2026-11-17: qb is the GSC
# default everywhere, E2 L FP16 is OBSOLETE): qb, E2 L's INT8 QAT (tools/amodal_corners/gsc/qat; bar lines 1-3 pass, line 4 -3 valid
# ml_gsc rows, 0185 equal; 8 SMs 2.87 vs 3.69 ms). Its engine is built from the Q/DQ ONNX (gsc_net.cpp build_engine: INT8 where the
# graph has Q/DQ, FP16 elsewhere). One pair serves ml_gsc_node, gsc_node (v3_gsc, ml_gsc two-process) and the self-check.
# gsc_onnx:= / gsc_engine:= given on the command line win; E2 L FP16 selected so still runs, loudly (gsc_obsolete_warning).
GSC_DEFAULT_ONNX = "models/learned/gsc_e2l_640x384.qb_int8.onnx"
GSC_DEFAULT_ENGINE = "models/learned/gsc_e2l_640x384.qb_int8.int8.engine"


def gsc_net_files(context, one=None):
    """the GSC net files the graph runs: the command line's gsc_onnx / gsc_engine, else qb INT8 (`one` is accepted and ignored: the
    default no longer depends on the process form)"""
    given = {k: _arg(context, k) for k in ("gsc_onnx", "gsc_engine") if _arg(context, k)}
    return given or dict(gsc_onnx=GSC_DEFAULT_ONNX, gsc_engine=GSC_DEFAULT_ENGINE)


def gsc_obsolete_warning(context):
    """print the loud OBSOLETE line when the GSC net selected on the command line is E2 L FP16; returns whether it did"""
    if any(_lr().gsc_obsolete(v) for v in gsc_net_files(context).values()):
        alert(f"[aigp launch] WARNING: {_lr().GSC_OBSOLETE_WARNING}", _lr().GSC_OBSOLETE_WARNING)
        return True
    return False


def form_record(context):
    """the bundle's `ml_gsc_form`: the process layout that runs, its GSC net files, and the GSC solver's opt-in switches"""
    one = combined(context)
    net = gsc_net_files(context, one)
    return dict(form_run="one process (ml_gsc_node)" if one else "two processes (ml_vision_node + gsc_node)", combined=one,
                gsc_green_sms=_green_sms(context), gsc_onnx=net.get("gsc_onnx", GSC_DEFAULT_ONNX),
                gsc_engine=net.get("gsc_engine", "beside the ONNX"), obsolete=any(_lr().gsc_obsolete(v) for v in net.values()),
                cuda_graph=cuda_graph(context),
                **solver_switches(context))


def _gsc_ended(event, context):
    if not context.is_shutdown:
        text = f"gsc_node ENDED (exit code {event.returncode}): no more GSC rows. On the ground, launch again"
        alert("[aigp launch] " + text, text, label="ERROR")


def gate_nodes(context, bundle, detector, gsc, cam_params, st=None, gsc_extra=None):
    """The gate path's nodes for detector (cpp | learned) and gsc: cpp is vision_node (the image source and the C++
    detector in one process), learned is ml_vision_node (image_source_node + the C++ main-net detector, TensorRT, in one process); gsc adds gsc_node (C++ / CUDA) on the same
    /camera/image and /vision/sightings (its ownership rules keyed on whichever detector is the primary). learned + gsc with
    ml_gsc_combined:=true: ml_gsc_node, the three in ONE process (the main net and GSC on two CUDA streams of one context).
    Every parameter that affects a row comes from the bundle's node_params (bundle_node_params): this function adds only the
    diagnostic output paths, the camera's own parameters (cam_params) and the paths of files made absolute for the node's cwd."""
    st = st or {}
    one = combined(context)
    if one and not (detector == "learned" and gsc):
        say(f"[aigp launch] note: ml_gsc_combined:=true is ml_gsc's process layout; ignored for this graph (detector {detector}, gsc {gsc})")
        one = False
    if detector == "learned" and (_arg(context, "net_runtime") or "trt") != "trt":
        raise RuntimeError("aigp launch: net_runtime:=%s -- the main net runs on TensorRT only (ml_detector_node, C++); onnxruntime is "
                           "an offline tool" % _arg(context, "net_runtime"))
    if detector not in ("cpp", "learned"):
        raise RuntimeError(f"aigp launch: detector:={detector}: cpp | learned")
    args = _aigp_args(bundle)
    diag_gsc = {}
    for k in ("gsc_stats", "gsc_dump"):                  # the nodes start in config/fastdds_shm/: a path given is made absolute here
        if _arg(context, k):
            diag_gsc[k] = os.path.abspath(os.path.expanduser(_arg(context, k)))
    diag_det = {}
    for k in ("det_stats", "ml_stats"):
        if _arg(context, k):
            diag_det[k] = os.path.abspath(os.path.expanduser(_arg(context, k)))
    # GSC takes the picture over DDS from the camera process: the 1.5 MB tap must go through shared memory, not UDP fragments. Fast DDS
    # loads DEFAULT_FASTRTPS_PROFILES.xml from the process's working directory, so the camera process and gsc_node start in
    # config/fastdds_shm/ (no environment variable); every path they are given is absolute or resolved against the repository. A local
    # run (the drone's graph, ros: fastdds_profile local) starts EVERY process in config/fastdds_local/ instead (dds_cwd), whose profile
    # has the same shared-memory segment
    dds = dds_cwd(bundle, gsc=gsc)
    if gsc:
        args = args + ["--aigp-shm-dir", "1"]              # these processes are started where the profile is: the node checks it is there

    def process(executable, extra, **kw):
        """one Node: the bundle's node_params of the sections this process hosts, then the launch's own (the camera's, the diagnostics')"""
        base = dict(**st, bundle=bundle)
        base.update(plan_node_params(context, *NODE_SECTIONS[executable]))
        return Node(package="aigp_nodes", executable=executable, output="screen", emulate_tty=True, arguments=args,
                    parameters=[base] + [cam_params] * (executable != "gsc_node") + [dict(extra)], ros_arguments=log_level_args(bundle),
                    additional_env=isolation_env(bundle), **dds, **kw)

    if detector == "learned":
        if one:
            # ml_gsc in ONE process: the camera, the main net and GSC (ml_gsc_node); every node's parameters to all three (each reads its own)
            return [process("ml_gsc_node", dict(**diag_det, **diag_gsc, **(gsc_extra or {})))]
        # ONE process, the camera and the detector with intra-process communication (ml_vision_node, as vision_node is for V3): between two
        # processes the tap is 1.5 MB of best-effort DDS traffic a frame and a third to a half of the frames are lost on the way
        nodes = [process("ml_vision_node", diag_det)]
    else:
        nodes = [process("vision_node", diag_det)]
    if gsc:
        # the C++ node (src/gsc_node.cpp: TensorRT, the CUDA solver; no Python on its path)
        nodes.append(process("gsc_node", dict(**diag_gsc, **(gsc_extra or {})), on_exit=_gsc_ended))
    return nodes


def gsc_arguments():
    return [
        DeclareLaunchArgument("gsc", default_value="false", description="true (with detector:=learned): gsc_node, the out-of-frame net"),
        DeclareLaunchArgument("gsc_onnx", default_value="", description="GSC's ONNX (default models/learned/gsc_e2l_640x384.qb_int8.onnx, its INT8 engine "
                              "beside it, built on the device when missing; gsc_e2l_640x384.onnx FP16 is OBSOLETE) or a TensorRT engine file"),
        DeclareLaunchArgument("gsc_engine", default_value="", description="GSC's TensorRT engine file (default models/learned/gsc_e2l_640x384.qb_int8.int8.engine)"),
        DeclareLaunchArgument("gsc_jpeg_q", default_value="", description="gsc_node's picture through JPEG of this quality first (default 0: off)"),
        DeclareLaunchArgument("gsc_cam", default_value="", description="gsc_node's camera (default: the detector's calibration file)"),
        DeclareLaunchArgument("gsc_policy", default_value="", description="gsc_node's rows to the fusion: frame (default: only on frames the "
                              "primary did not range) | owner (the near-owner rule)"),
        DeclareLaunchArgument("gsc_stats", default_value="", description="gsc_node's counts and per-frame timings, a JSON file"),
        DeclareLaunchArgument("gsc_dump", default_value="", description="diagnostics: gsc_node's JSON-lines dump of every primary frame it received "
                              "and every solved frame (instances, kept rows, verdict); tools/ros2/ml_gsc_combined_check.py compares two"),
        DeclareLaunchArgument("cuda_graph", default_value="true", description="the main net's and GSC's TensorRT launches as one "
                              "captured CUDA graph each, at set-up (bit-identical rows; about 0.5 ms off the one-process frame at 8 SMs); false: one launch per kernel"),
        DeclareLaunchArgument("gsc_fast_solve1", default_value="false", description="GSC solver opt-in (lever 3): a preemptive solve in one "
                              "GPU call, bit-identical; default false (native/gsc/gsc_fastpath.hpp)"),
        DeclareLaunchArgument("gsc_fast_ncand", default_value="0", description="GSC solver opt-in (lever 3, changes the output): at most N "
                              "refine candidates a solve (7 passes the bar); default 0 = off"),
        # the solver's run-time switches (native/gsc/gsc_options.hpp; environment variables GSC_FAST_* / GSC_GREEN_SMS until 2026-11-11)
        DeclareLaunchArgument("gsc_fast_preempt", default_value="", description="gsc_node: the solver's preemptive supports, stride,top "
                              "(default 8,64; a stride <= 1: every pose's full support)"),
        DeclareLaunchArgument("gsc_fast_print_pre", default_value="", description="gsc_node: the print registration's preemption, "
                              "stride,top (default 4,16; a stride <= 1: every shift)"),
        DeclareLaunchArgument("gsc_fast_ref_sub", default_value="", description="gsc_node: the refine's subset phase, stride,last "
                              "(default 1,2: off)"),
        DeclareLaunchArgument("gsc_fast_preempt_check", default_value="", description="gsc_node diagnostics: every pose's full support "
                              "too, the candidates compared (default false)"),
        DeclareLaunchArgument("gsc_fast_print_check", default_value="", description="gsc_node diagnostics: every shift's full "
                              "correlation too (default false)"),
    ]


def recording_start(log):
    """(rec_t0 s, fc_records): the recording's time zero -- its first FC record (fc_*), the record log_replay_node plays first; a
    recording with NO FC records (a look recorded with fc:=none) has its first camera_frame record instead -- and whether it has FC
    records at all. A log with neither has nothing to replay: refused, by name."""
    sys.path.insert(0, os.path.join(repo_dir(), "onboard"))
    from topic_log import iter_records
    cam_t0 = None
    for r in iter_records(log, on_truncated="stop"):
        if r["type"] != "data":
            continue
        if r["topic"].startswith("fc_"):
            return r["timestamp_ns"] * 1e-9, True
        if cam_t0 is None and r["topic"] == "camera_frame":
            cam_t0 = r["timestamp_ns"] * 1e-9
    if cam_t0 is None:
        raise RuntimeError(f"aigp launch: {log} has no FC records (fc_*) and no camera_frame records: nothing to replay")
    return cam_t0, False


def recorded_run(bundle, run, box_ids, rc_tuning, sensor_flags, pid_profile, lead_s, first_frame=-1, time_scale=1.0, fc_optional=False):
    """A recorded run's inputs in place of the FC link and the camera: log_replay_node plays the run's FC records (its first one
    `lead_s` after now; at `time_scale` x real time, its clock then the graph's /clock) and `cam` is the camera's parameters (source
    mkv: the run's camera.mkv on the recording's times). Returns dict(replay, cam, log, rec_t0, t_start, st: use_sim_time or {},
    fc_records). replay.launch.py's inputs; drone.launch.py's bench_replay:=.
    A recording without FC records (a look recorded with fc:=none: no FC process ran) is refused unless `fc_optional` (look.launch.py:
    its graph needs no FC); then there is no log_replay_node (replay None: nothing to play), the time zero is the first camera_frame
    record and only the camera is replayed."""
    import time
    run = os.path.abspath(os.path.expanduser(run))
    log = os.path.join(run, "flight.aigplog")
    rec_t0, fc_records = recording_start(log)
    if not fc_records and not fc_optional:
        raise RuntimeError(f"aigp launch: {log} has no FC records (fc_*; recorded without the FC, e.g. a look with fc:=none): this replay "
                           "plays the recorded FC to the sequencer and cannot run without it (look.launch.py replay:= replays such a recording)")
    t_start = time.monotonic() + float(lead_s)
    scale = float(time_scale or 1.0)
    if not scale > 0:
        raise RuntimeError("aigp launch: time_scale:= must be > 0")
    st = dict(use_sim_time=True) if scale != 1.0 else {}
    if st and not fc_records:
        raise RuntimeError("aigp launch: time_scale:= needs log_replay_node's /clock, and a recording without FC records has none")
    replay = None
    if fc_records:
        replay = node("log_replay_node", bundle, log=log, rec_t0=rec_t0, t_start=t_start, box_ids=[int(x) for x in box_ids],
                      rc_tuning=[int(x) for x in rc_tuning], sensor_flags=int(sensor_flags), pid_profile=int(pid_profile), time_scale=scale)
    cam = dict(bundle=bundle, source="mkv", path=os.path.join(run, "camera.mkv"), log=log, rec_t0=rec_t0, t_start=t_start,
               first_frame=int(first_frame), **st)
    return dict(replay=replay, cam=cam, log=log, rec_t0=rec_t0, t_start=t_start, st=st, fc_records=fc_records)


# the node names (rclcpp::Node(name)) of each executable: its run_file.NODE_PARAMS sections. A composed process has several
NODE_SECTIONS = {"estimator_node": ("estimator",), "fc_link_node": ("fc_link",), "logger_node": ("logger",), "guidance_node": (),
                 "sequencer_node": (), "log_replay_node": (), "sim_node": (),
                 "vision_node": ("gate_detector", "image_source"), "ml_vision_node": ("gate_detector", "image_source"),
                 "gsc_node": ("gsc",), "ml_gsc_node": ("gate_detector", "image_source", "gsc", "ml_gsc")}
_NP_CACHE = {}


def bundle_node_params(bundle, *nodes):
    """the bundle's node_params of `nodes`, merged into one dict (the parameters a process hosting them is given); a node whose section
    the bundle lacks gives nothing here -- the node itself refuses to start without it"""
    import json
    if not os.path.exists(bundle):
        return {}                                        # the node itself refuses a bundle that is not there
    key = (bundle, os.path.getmtime(bundle))
    if key not in _NP_CACHE:
        with open(bundle, encoding="utf-8") as f:
            _NP_CACHE[key] = (json.load(f).get("node_params") or {})
    out = {}
    for n in nodes:
        out.update(_NP_CACHE[key].get(n) or {})
    return out


def plan_node_params(context, *nodes):
    """the run's node parameters of `nodes` merged into one dict: the plan's (the same values the bundle holds)"""
    pl = make_plan(context)
    out = {}
    for n in nodes:
        out.update(pl["node_params"].get(n) or {})
    return out


def _aigp_args(bundle):
    """the bundle's path as a plain command-line argument (before --ros-args): a node reads the DDS domain id from it BEFORE rclcpp::init,
    so it can be set without an environment variable (aigp_nodes/bundle_params.hpp aigp::init)"""
    return ["--aigp-bundle", bundle]


_ISOLATION = {}


def isolation_env(bundle):
    """The environment a process of a simulator run that shares its machine is given, from the bundle's `ros` section (written from a
    committed slot of tools/ros2/sim_isolation.yaml by bundle.py --slot, recorded in resolved_run.json): the ROS domain (when not 0),
    gz-transport's partition and Fast DDS's port mapping file. These third parties read them from variables alone; nothing here is read
    from the caller's shell. None when the run has none of them (a flight: nothing is given)."""
    if bundle not in _ISOLATION:
        import json
        if not os.path.isfile(bundle):     # a graph test's stand-in path: there is no run, so nothing to give (a launch always has its bundle)
            return None
        with open(bundle, encoding="utf-8") as f:
            ros = json.load(f).get("ros") or {}
        env = {}
        if ros.get("domain_id"):
            env["ROS_DOMAIN_ID"] = str(int(ros["domain_id"]))
        if ros.get("gz_partition"):
            env["GZ_PARTITION"] = str(ros["gz_partition"])
        if ros.get("fastdds_profiles_file"):
            env["FASTRTPS_DEFAULT_PROFILES_FILE"] = os.path.join(repo_dir(), ros["fastdds_profiles_file"])
        if env:
            say(f"[aigp launch] isolation environment given to the graph's processes (bundle ros; tools/ros2/sim_isolation.yaml): {env}")
        _ISOLATION[bundle] = env or None
    return _ISOLATION[bundle]


_DDS = {}


def dds_cwd(bundle, gsc=False):
    """{cwd: DIR} or {}: where a process of this run starts, so that Fast DDS loads DIR/DEFAULT_FASTRTPS_PROFILES.xml (no environment
    variable). The bundle's ros.fastdds_profile `local` (the drone's graph: drone.launch.py, look.launch.py; Neel 2026-12-05): EVERY
    process in config/fastdds_local (shared memory + UDP on 127.0.0.1 only, no multicast), the installed file checked against the sha256
    the bundle recorded from the repository (a workspace built before the profile changed is refused). `shm`: the camera / detector process
    and gsc_node (gsc=True) in config/fastdds_shm. Otherwise Fast DDS's defaults (the working directory the launch was started in)."""
    if bundle not in _DDS:
        import hashlib
        import json
        ros, b = {}, {}
        if os.path.isfile(bundle):     # a graph test's stand-in path: there is no run
            with open(bundle, encoding="utf-8") as f:
                b = json.load(f)
            ros = b.get("ros") or {}
        prof = ros.get("fastdds_profile")
        d = None
        if prof == "local":
            rd = str((b.get("log") or {}).get("runs_dir") or "")
            if rd and not os.path.isabs(rd):          # the processes start in the profile's directory: a relative path would land there
                raise RuntimeError(f"aigp launch: runs_dir {rd!r} is relative and every process of this run starts in config/fastdds_local: "
                                   "give runs_dir as an absolute path (or ~/...)")
            d = os.path.join(get_package_share_directory("aigp_nodes"), "config", "fastdds_local")
            xml = os.path.join(d, "DEFAULT_FASTRTPS_PROFILES.xml")
            if not os.path.isfile(xml):
                raise RuntimeError(f"aigp launch: the run is localhost-only (ros: fastdds_profile local) and {xml} is not installed: build the workspace again")
            with open(xml, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            if ros.get("fastdds_profile_sha256") and sha != ros["fastdds_profile_sha256"]:
                raise RuntimeError(f"aigp launch: {xml} (sha256 {sha[:12]}) is not the repository's {ros.get('fastdds_profile_file')} (sha256 "
                                   f"{ros['fastdds_profile_sha256'][:12]}): build the workspace again")
            say(f"[aigp launch] transport: {ros.get('transport')}; every process starts in {d} (ROS domain {ros.get('domain_id')})")
        _DDS[bundle] = (prof, d)
    prof, d = _DDS[bundle]
    if prof == "local":
        return dict(cwd=d)
    if prof == "shm" and gsc:
        return dict(cwd=os.path.join(get_package_share_directory("aigp_nodes"), "config", "fastdds_shm"))
    return {}


_LL_CACHE = {}
LOG_LEVELS = ("debug", "info", "warn", "error", "fatal")   # launch_keys.LAUNCH_KEYS["log_level"]


def bundle_log_level(bundle):
    """the run's `log_level` launch argument as the bundle records it (launch_args), else the default: every aigp node is started with
    ROS's own --ros-args --log-level LEVEL (2026-12-08). A bundle made before the argument existed has none: the default"""
    import json
    default = _rf().LAUNCH_DEFAULTS["log_level"]
    if not os.path.exists(bundle):
        return default
    key = (bundle, os.path.getmtime(bundle))
    if key not in _LL_CACHE:
        with open(bundle, encoding="utf-8") as f:
            v = (json.load(f).get("launch_args") or {}).get("log_level")
        lv = str((v[0] if isinstance(v, (list, tuple)) else v) or default)
        if lv not in LOG_LEVELS:                         # typed log_level:=verbose would make every node refuse its --ros-args
            raise RuntimeError(f"aigp launch: log_level:={lv}: one of {' | '.join(LOG_LEVELS)}")
        _LL_CACHE[key] = lv
    return _LL_CACHE[key]


def log_level_args(bundle):
    return ["--log-level", bundle_log_level(bundle)]


def node(executable, bundle, name=None, **params):
    p = dict(bundle=bundle)
    p.update(bundle_node_params(bundle, *NODE_SECTIONS.get(executable, ())))
    p.update(params)                                     # a launch's own value for a parameter wins, and the node records that it was overridden
    return Node(package="aigp_nodes", executable=executable, name=name, output="screen", emulate_tty=True,
                arguments=_aigp_args(bundle), parameters=[p], ros_arguments=log_level_args(bundle),
                additional_env=isolation_env(bundle), **dds_cwd(bundle))


def estimator_params(context):
    """the estimator's parameters: the run's node_params (the bundle holds the same; the node reads its own from it and records them)"""
    return plan_node_params(context, "estimator")


def stack(bundle, context, use_sim_time=False, **seq_params):
    """The nodes every graph has: the estimator, guidance, the sequencer and the logger. The
    session ends when the sequencer does. `use_sim_time`: every one of them on the graph's /clock
    (gazebo.launch.py with the bundle's sim.real_time_factor below 1: sim_node's paced clock)."""
    st = dict(use_sim_time=True) if use_sim_time else {}
    sequencer = node("sequencer_node", bundle, **st, **seq_params)
    return [
        node("logger_node", bundle, **st, **plan_node_params(context, "logger")),
        node("estimator_node", bundle, **st, **estimator_params(context)),
        node("guidance_node", bundle, **st),
        sequencer,
        RegisterEventHandler(OnProcessExit(target_action=sequencer, on_exit=[EmitEvent(event=Shutdown(reason="the sequencer ended"))])),
    ]
