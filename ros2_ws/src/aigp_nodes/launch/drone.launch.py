"""The stack on the drone: the FC link on the serial port, the camera and the gate detector (one
process, when the command line flies on the camera: --gate-source camera), the estimator,
guidance, the sequencer and the logger.

    ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml             a DRY RUN (props off: the default)
    ros2 launch aigp_nodes drone.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml fly:=true   PROPS ON

(day one's first autonomous run, Neel 2026-12-05: the camera 0 deg up, 57.0 s a lap; on the rebuilt course the walk's own
runs/planned/ml_gsc_pq1_walked_NNNN_tilt00_lap60.yaml. runs/planned/ml_gsc_course.yaml, the camera 25 deg up, is the later
competition file.)

DRY BY DEFAULT (Neel 2026-12-05: "we need to do dry runs potentially with no props running"): without `fly:=true` TYPED on the command
line the run is start_sequence's --dry-run -- the whole graph runs as in flight, the throttle never leaves idle, the phases after the
engage run on their timers. `fly` is never taken from a yaml (refused there, as `dry_run` is) or from a recorded run (run:=<resolved_run.json>
relaunches dry unless fly:=true is typed again). The banner and the run's record (bundle `flight`, seq.dry_run) say DRY RUN or FLY. An
argument this launch does not have (`dry_run:=true`) is refused, naming it.

The pilot arms and gives the override on the transmitter, exactly as with start_sequence.py; ARM
is never sent by the stack. Arm when the console prints `preflight    PASS, arm now`.

THE CONSOLE (quiet by default, 2026-12-10, Alexander; quiet_console.py): the target lap, the drone, the camera angle and the detector,
then one line when something is done (preflight, armed, engaged, takeoff, each lap's time, landed) and one for each warning and error.
`verbose:=true` is the console as before: the banner, every phase, verdict and FAIL / WARN event. `log_level:=info` (the default is warn,
2026-12-08) is verbose with the nodes' INFO lines and the settings table too. events.txt, resolved_run.json and flight.aigplog are the
same either way.

ONE RUN FILE (2026-11-20): `run:=runs/planned/ml_gsc.yaml` and nothing else determines the whole run -- the drone, the profile, every launch
argument, every node parameter, the DDS domain (seqlib/run_file.py; `python3 -s tools/ros2/bundle.py --run FILE --print` shows what a
file resolves to without launching). `override:="gsc.gsc_max_hz=20"` and a launch argument typed on the command line still win, and are
listed under `overrides` in the bundle and in resolved_run.json, which the run's folder gets beside bundle.json.

THE GATE NODES: `detector_mode:=ml_gsc` is the default here and in every launch file (Neel 2026-11-12, again 2026-11-23; it supersedes the 2026-11-11
`v3` drone default only); `v3_gsc` / `v3` / `ml` (the main net alone, 2026-12-06) / `v1pv2_gsc`
(V1pV2 + GSC, 2026-12-06) are the others (aigp_launch_common.py has the table). The mode that is set is the mode that runs:
`detector_mode:=auto` was removed 2026-11-10 and is refused, and nothing switches the mode.

ONE PROCESS (`ml_gsc_combined:=true`, the default here since 2026-11-11 and in every launch file since 2026-11-12): ml_gsc runs as ml_gsc_node,
the camera, the main net and GSC in one process (two CUDA streams, the main net's at the highest
priority; GSC's cascade rule on the main net's frames in process). `ml_gsc_combined:=false` is the
two-process graph (ml_vision_node + gsc_node), as before. Same frames, same rows: bit for bit on
replays of gollum_0127, gollum_0135 and frodo_0200 (docs/architecture/gsc-realtime.md, "Sixth
pass"). The bundle's `ml_gsc_form` (form_run, combined, gsc_green_sms) records which form ran.

THE SELF-CHECK (`probe:=true`, the default here): with ml_gsc, mode_probe (src/mode_probe.cpp,
docs/runbooks/mode-probe.md) times the form that runs (one process here by default: --form one;
two with ml_gsc_combined:=false) on a canned clip at the camera rate before the graph is built. It is advisory. Passed: one line. Failed, or could not
run (no binary, no clip, timeout, crash): a multi-line WARNING banner with the reasons, and ml_gsc
runs anyway, as set. `probe_strict:=true` aborts the launch with the reasons instead.
`probe:=false` skips it; v3 / v3_gsc / ml / v1pv2_gsc are never probed. `probe_clip:=` the clip (default
<repo>/models/probe/probe_clip.mkv, its .pose.csv beside it), `probe_camera_hz:=` (default the
bundle's camera fps, else 30), `probe_margin:=` (0.85), `probe_force:=true` (measure again over a
cached verdict), `probe_timeout_s:=` (120, engine builds included). The verdict goes in the bundle
(`mode_probe`, advisory: true, so each run's bundle.json has it) and in <runs_dir>/mode_probe/.
The probe changes no system setting. `detector_mode:=none` (empty means the same) is the graph as before 2026-11-09:
vision_node on the camera when the bundle has one, no GSC. A command line that flies no camera in
map mode needs that explicit none mode; ml_gsc refuses it.

BENCH WITHOUT THE DRONE (`bench_replay:=CASE.json`, default empty: off; 2026-11-11): the same graph with a recorded run's
inputs in place of the FC link and the camera, so the drone launch starts on a laptop without hardware: log_replay_node plays
the run's FC records (no serial port is opened, nothing is sent to an FC) and the camera is the run's camera.mkv (source mkv)
instead of the GStreamer pipeline. CASE.json: {"run": <the run's directory>, "box_ids": [...], "rc_tuning": [...],
"sensor_flags": 35, "pid_profile": 2, "lead_s": 8, "first_frame": -1} (tools/replay/cases.yaml's fc values). The session
ends when the recording does. A smoke test of the launch, never a flight form.

The run is logged as flight.aigplog, as on the drones today, with the camera's video beside it (camera.mkv and
camera_video.json: about 1 MB a second; `record_video:=false` leaves it out). The rosbag2 sink is for bench and
simulation sessions: on a laptop it cost the logger about as much CPU again and 5x the bytes, and
it has not been measured on the board. `sink:=rosbag2` alone is refused here; `sink:=rosbag2
bag_on_drone:=true` says it is meant.
"""
import json
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aigp_launch_common as common  # noqa: E402


def _setup(context):
    # the first call resolves the whole run (every launch argument, the node parameters, the transport): from here common._arg() reads it
    common.refuse_unknown_arguments(context, _arguments())     # dry_run:=true, a typo: refused, never ignored
    common.make_plan(context, launch="drone")
    console = common.console_actions(context)         # quiet, or (verbose:=true) as before: first, so it has every line below
    if common._arg(context, "sink") == "rosbag2" and common._arg(context, "bag_on_drone").lower() not in ("1", "true", "yes"):
        raise RuntimeError("drone.launch.py: sink:=rosbag2 costs the logger about as much CPU again and is unmeasured on the "
                           "board; add bag_on_drone:=true if that is meant (the run is always logged as flight.aigplog)")
    detector, gsc, mode, bundle = common.mode_and_bundle(context, launch="drone")
    bench = common._arg(context, "bench_replay")
    if not bench:
        common.refuse_missing_engines(bundle)           # the flying form: an engine file missing is a refusal with its build command
    if bench:                                         # a recorded run in place of the FC link and the camera (no hardware)
        with open(os.path.expanduser(bench), encoding="utf-8") as f:
            case = json.load(f)
        r = common.recorded_run(bundle, case["run"], case["box_ids"], case["rc_tuning"], case.get("sensor_flags", 35),
                                case.get("pid_profile", 0), case.get("lead_s", 8.0), first_frame=case.get("first_frame", -1))
        common.say(f"[drone launch] bench_replay: {r['log']} in place of the FC link and the camera (no serial port, no camera)")
        nodes, cam = [r["replay"]], r["cam"]
        tail = [RegisterEventHandler(OnProcessExit(target_action=r["replay"],
                                                   on_exit=[EmitEvent(event=Shutdown(reason="the recording ended"))]))]
    else:
        video = common._truthy(common._arg(context, "record_video"))
        nodes, cam, tail = [common.node("fc_link_node", bundle)], dict(bundle=bundle, source="gst", record_video=video), []
    common.flight_banner(bundle)                      # (verbose) DRY RUN or FLY, from the bundle the nodes read
    with open(bundle, encoding="utf-8") as f:
        vision = json.load(f).get("vision")
    if mode:
        if not (vision or {}).get("map_mode"):
            raise RuntimeError(f"drone.launch.py: detector_mode:={mode} needs the camera in map mode (--gate-source camera "
                               "--gate-map); give detector_mode:=none for a graph without the gate nodes' modes")
        nodes += common.gate_nodes(context, bundle, detector, gsc, cam)
    elif vision is not None:                          # the graph as before detector_mode: the C++ detector on the camera, or with no
        name = "vision_node" if "detector" in vision else "image_source_node"           # gate source the camera alone, recorded
        nodes.append(common.node(name, bundle, **{k: v for k, v in cam.items() if k != "bundle"}))
    return console + nodes + common.stack(bundle, context) + tail


def _arguments():
    return common.arguments() + [
        DeclareLaunchArgument("drone", default_value="", description="fly the run file on THIS drone instead of its own `drone:` (its calibration, "
                              "settings and only FC dump; fc_dump:= names one of several). Empty: the run file's"),
        DeclareLaunchArgument("bag_on_drone", default_value="false", description="allow sink:=rosbag2 on the drone"),
        DeclareLaunchArgument("record_video", default_value="true", description="the camera's own encoded stream into each run's camera.mkv, "
                              "from the log's preroll_s before the arm; false: no video"),
        DeclareLaunchArgument("bench_replay", default_value="", description="bench only: a recorded run (CASE.json) in place of the FC "
                              "link and the camera, to start the drone launch without hardware (empty: off, the flight form)"),
        DeclareLaunchArgument("fly", default_value="false", description="true: PROPS ON (typed on the command line every time; never from "
                              "a yaml or a record). Without it the run is a DRY RUN: the throttle never leaves idle"),
        DeclareLaunchArgument("verbose", default_value="false", description="true: the whole console (the launch's lines, every event and "
                              "banner), as before 2026-12-10. Without it: the run's facts, what is done, warnings and errors (quiet_console.py)"),
        *common.mode_arguments(default_probe="true"), *common.gsc_arguments()]


def generate_launch_description():
    return LaunchDescription(common.given_arguments() + _arguments() + [OpaqueFunction(function=_setup)])
