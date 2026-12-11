"""THE LOOK: the drone outside the cage, pointed in at the course, before any flight (2026-11-23). Nothing flies.

    ros2 launch aigp_nodes look.launch.py run:=runs/planned/ml_gsc_course_tilt00_lap60.yaml    the live look (default 120 s), day one's camera 0 deg up
    ros2 launch aigp_nodes look.launch.py run:=runs/planned/ml_gsc_course.yaml look_s:=60 fc:=none        a 60 s look, no FC
    ros2 launch aigp_nodes look.launch.py run:=RUNFILE replay:=~/flightlogs/NNNN_look probe:=false    a recorded look, replayed

The flight's own run file, so the camera and the detectors are exactly the flight's: the mode is the run file's detector_mode
(ml_gsc_course.yaml: ml_gsc). Another mode is ITS OWN run file (docs/runbooks/use-gsc.md, "Flying another detector"): a run file
that names its detector (ml_gsc_course.yaml's gate_detector: learned) refuses a detector_mode:= that disagrees, and nothing here
switches the mode for you. The graph (look_plan.py): the FC link READ-ONLY (fc_link_node read_only:=true: MSP requests
only, no RC stream) or none (`fc:=none`), the camera (GStreamer, the flight's pipeline) with camera.mkv written into the run
(record_video:=true), the mode's gate nodes, the estimator, the logger and look_node. NO guidance_node and NO sequencer_node: nothing
in this graph computes or sends a stick command, and nothing can arm the FC. If the FC reports ARMED the look ends at once and says so
(this graph cannot disarm it: the pilot does). The pad checks and the takeoff's tilt refusal are the sequencer's and are not here,
unchanged: they belong to the flight, on the pad.

No course pose: the drone is not on the pad, so the estimator's map fusion is never started and no row is fused. look_node seeds the
estimator from a rest window (`rest_s`, 2 s: SET THE DRONE DOWN STILL at the start) with a fixed stand-in yaw (`spawn_yaw_rad`, 0:
the heading is unknown and nothing the detectors or GSC read depends on it), so /est/state carries the FC's roll and pitch for GSC
and the detectors' level frame. With fc:=none there is no IMU, and the estimator publishes /est/state only on an IMU sample: there is
NO /est/state (not a level one) and no est record. GSC then has no attitude and every group abstains; the detectors have no level
frame. The run says so (look_plan.py).

Recorded in <runs_dir>/NNNN_look/: camera.mkv + camera_video.json (its first camera frame), flight.aigplog (the FC's records, the
camera's frames, the estimator), look_rows.jsonl (every /vision/sightings array: the live detector's output), events.txt, meta.json
("look": the counts, the seed, why it ended), bundle.json and resolved_run.json. tools/look_eval.py replays it through every mode.

`replay:=DIR` (a recorded look, or any run with camera.mkv and flight.aigplog): log_replay_node plays its FC records in place of the
FC link (no serial port is opened) and the camera is its camera.mkv (the bench-replay path, aigp_launch_common.recorded_run); the
FC facts log_replay_node needs are look_plan.REPLAY_FC's fixed stand-ins (nothing here reads them). A look recorded with fc:=none has
no FC records: its replay has no log_replay_node (nothing to play), the recording's time zero is its first camera frame, and the
graph is the fc:=none one again (no /est/state). The session ends when the recording does.

`piloted:=true` (with replay:=, 2026-11-25): a PILOTED flight recorded by onboard/sysid_logger.py (meta.yaml: its first camera frame
is camera.video_first_frame) replayed with the course fusion ON, so the estimator's `est` records are a vision-corrected velocity track
(tools/sysid/piloted_velocity.py makes it and hands it to tools/sysid/plant_compare.py; docs/runbooks/piloted-plant-flight.md). The
graph is the same (no guidance, no sequencer, nothing commands anything: a replay opens no port); look_node starts the fusion on the
pad after its seed and stands in for the sequencer's control tick and liftoff rule (look_node.cpp fuse_map), and the seed's yaw is the
run file's spawn yaw (--spawn-yaw-deg: the pad's heading), as a flight's. The run is <runs_dir>/NNNN_piloted/.
"""
import json
import math
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aigp_launch_common as common  # noqa: E402
import look_plan  # noqa: E402


def _setup(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)
    common.refuse_unknown_arguments(context, _arguments())     # a typo, or fly:= (the look cannot arm): refused, never ignored
    common.make_plan(context, launch="look")
    detector, gsc, mode, bundle = common.mode_and_bundle(context, launch="look")
    if not mode:
        raise RuntimeError("look.launch.py: the look runs a detector mode (ml_gsc | v3_gsc | v3 | ml | v1pv2_gsc), not detector_mode:=none")
    with open(bundle, encoding="utf-8") as f:
        vision = json.load(f).get("vision")
    if not (vision or {}).get("map_mode"):
        raise RuntimeError(f"look.launch.py: detector_mode:={mode} needs the camera in map mode (the flight profile's --gate-source camera --gate-map)")
    replay = arg("replay")
    r = None
    try:
        piloted = common._truthy(arg("piloted"))
        look_plan.graph(fc=arg("fc"), replay=arg("replay"), piloted=piloted)     # fc:= (and piloted:= needing replay:=) checked first
        if replay:
            replay = look_plan.check_recording(replay)
            ff = look_plan.first_frame(replay)
            fc = look_plan.REPLAY_FC
            r = common.recorded_run(bundle, replay, fc["box_ids"], fc["rc_tuning"], fc["sensor_flags"], fc["pid_profile"],
                                    float(arg("lead_s")), first_frame=ff, fc_optional=True)
        nodes_plan = look_plan.graph(fc=arg("fc"), replay=replay, replay_fc=bool(r and r["fc_records"]), piloted=piloted)
    except look_plan.LookError as e:
        raise RuntimeError(str(e)) from None
    nodes, tail = [], []
    if replay:
        if r["fc_records"]:
            print(f"[look launch] replay of {replay}: its FC records and camera.mkv (first camera frame {ff}); no serial port, no camera",
                  flush=True)
            nodes.append(r["replay"])
        else:
            print(f"[look launch] replay of {replay}: camera.mkv only (first camera frame {ff}) -- the recording has NO FC records (recorded "
                  "with fc:=none): no FC source, no IMU, so no /est/state (GSC abstains: no attitude; the detectors have no level frame)",
                  flush=True)
        cam = r["cam"]
    else:
        common.refuse_missing_engines(bundle)
        cam = dict(bundle=bundle, **look_plan.camera_params(test_source=common._truthy(arg("test_source"))))
        print(f"[look launch] LIVE look, {mode}: the camera recorded into the run, the FC link {arg('fc')} -- nothing here commands the FC",
              flush=True)
    look = None
    for exe, extra in nodes_plan:
        if exe == "log_replay_node":
            continue                                       # made by recorded_run above
        if exe == "logger_node":
            nodes += common.gate_nodes(context, bundle, detector, gsc, cam)      # the mode's gate nodes: the camera's process first
            nodes.append(common.node("logger_node", bundle, **common.plan_node_params(context, "logger")))
        elif exe == "estimator_node":
            nodes.append(common.node("estimator_node", bundle, **common.estimator_params(context)))
        elif exe == "look_node":
            yaw = float(arg("spawn_yaw_rad"))
            if piloted:                                    # a flight's seed: the pad's heading from the run file, not the stand-in
                with open(bundle, encoding="utf-8") as f:
                    yaw = math.radians(float(json.load(f)["seq"]["spawn_yaw_deg"]))
                print(f"[look launch] PILOTED replay: the course fusion on from the pad, seed yaw {math.degrees(yaw):g} deg (the run "
                      "file's spawn yaw); nothing in this graph commands anything", flush=True)
            look = common.node("look_node", bundle, look_s=float(arg("look_s")), rest_s=float(arg("rest_s")),
                               spawn_yaw_rad=yaw, **extra)
            nodes.append(look)
        else:
            nodes.append(common.node(exe, bundle, **extra))
    tail.append(RegisterEventHandler(OnProcessExit(target_action=look, on_exit=[EmitEvent(event=Shutdown(reason="the look ended"))])))
    return nodes + tail


def _arguments():
    return common.arguments() + [
        DeclareLaunchArgument("drone", default_value="", description="fly the run file on THIS drone instead of its own `drone:` (its calibration, "
                              "settings and only FC dump; fc_dump:= names one of several). Empty: the run file's"),
        DeclareLaunchArgument("look_s", default_value="120", description="s the look records (0: until Ctrl-C, or until a replay's recording ends)"),
        DeclareLaunchArgument("rest_s", default_value="2.0", description="s of the estimator's rest window at the start: the drone set down still"),
        DeclareLaunchArgument("spawn_yaw_rad", default_value="0.0", description="the seed's yaw: a FIXED stand-in (the course heading is unknown "
                              "outside the cage; nothing the detectors or GSC read depends on it)"),
        DeclareLaunchArgument("fc", default_value="read_only", description="read_only: the FC link with MSP requests only (no RC stream) | "
                              "none: no FC process (no IMU: the estimator is not seeded and publishes no /est/state)"),
        DeclareLaunchArgument("replay", default_value="", description="a recorded look's directory: replayed in place of the FC link and the camera"),
        DeclareLaunchArgument("test_source", default_value="false", description="a LAPTOP rehearsal of the live look: GStreamer's videotestsrc "
                              "in place of the Argus camera (the recording path, camera.mkv into the run, exercised without the drone)"),
        DeclareLaunchArgument("lead_s", default_value="8.0", description="replay: s from the launch to the recording's first record"),
        DeclareLaunchArgument("piloted", default_value="false", description="with replay:=, a piloted flight (sysid_logger) replayed with the "
                              "course fusion on, for its velocity (tools/sysid/piloted_velocity.py)"),
        *common.mode_arguments(default_probe="false"), *common.gsc_arguments()]


def generate_launch_description():
    return LaunchDescription(common.given_arguments() + _arguments() + [OpaqueFunction(function=_setup)])
