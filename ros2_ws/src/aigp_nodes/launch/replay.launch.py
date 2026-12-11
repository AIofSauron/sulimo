"""A recorded run through the ROS graph: its FC inputs (log_replay_node) and its camera.mkv through
the detector mode's gate nodes (aigp_launch_common.gate_nodes: ml_gsc_node by default; under
detector_mode:=none vision_node, the image source and the C++ gate detector in one process), into the
estimator, guidance, the sequencer and the logger. The ROS side of tools/replay.

    ros2 launch aigp_nodes replay.launch.py run:=~/flightlogs/gollum/0185_auto \\
        args:="--drone gollum --profile course --native-cuda allow --runs-dir /tmp/runs" \\
        box_ids:="0,1,2,..." rc_tuning:="55,0,75,..." sensor_flags:=35 pid_profile:=2

tools/ros2/fly.py replay CASE fills these from tools/replay/cases.yaml. The recording plays in
real time from its first FC record; it is open loop, as the Python replay is.

`detector:=` and `gsc:=` pick the gate nodes only under `detector_mode:=none` (a mode sets both, and refuses values that
disagree). `detector:=learned` runs the camera (source mkv) and the main net (C++, TensorRT) in one process, ml_vision_node, as
gazebo.launch.py does, for a bundle flown with --gate-detector learned. `gsc:=true` (with detector:=learned) adds GSC (the
out-of-frame net, C++ / CUDA) on the newest frame: with ml_gsc_combined:=true (the default) the three run as one process,
ml_gsc_node; with false, gsc_node runs beside ml_vision_node. Its rank-k partial rows go on /vision/sightings beside the main
net's; the estimator fuses them only with the bundle's partial update on (--gate-map-preset gpn).
`gsc_onnx:=` the E2 L ONNX (its FP16 engine beside it) or a TensorRT engine, `gsc_cam:=` its camera (default: the detector's calibration
file), `gsc_jpeg_q:=` a JPEG round trip of its picture (default off), `gsc_stats:=` its counts and timings (a JSON file). The default
(2026-11-12) is detector_mode ml_gsc as one process (ml_gsc_node, GSC on qb INT8); `detector_mode:=none` (empty means the same) runs the graph as
before (vision_node, no GSC), as a bundle:= made for another graph needs. No node is given an environment variable (docs/runbooks/use-gsc.md).

`detector_mode:=v3|v3_gsc|ml_gsc|ml|v1pv2_gsc` picks the gate nodes and their fusion in one switch (aigp_launch_common.py has the
table): v3 the V3 detector with the fusion as flown, v3_gsc V3 + GSC with the gpn fusion, ml_gsc the main net + GSC
(runs/detector/ml_main_net.yaml), ml the main net alone (ml_vision_node, the same options as ml_gsc), v1pv2_gsc V1pV2 + GSC (as v3_gsc without
V3's arms). The main net runs on TensorRT in C++ (the engine built from the ONNX at install
time, `onboard/net_engine.py build`, refused when missing; `net_engine:=` another).

`time_scale:=S` (default 1; 2026-11-11, for comparisons, not a flight form): the recording plays at S x real time. log_replay_node's
clock is then the graph's /clock and every other node runs on it (use_sim_time), as gazebo.launch.py's paced simulator: at S = 0.2 a
detector five times slower than the camera still takes every frame and its rows stay fresh, so two graphs (ml_gsc_combined:=true /
false) process the same frames. lead_s:= is then in the graph's time (S x the wall time). `gsc_att:=log` (default est) gives GSC the
recording's own estimator attitude instead of the live estimator's, which depends on the rows it fused and when, and keys its RANSAC
draws on the recording's capture time instead of this session's (a session's clock starts anew each launch): with both, two
replays feed GSC the same inputs (tools/ros2/ml_gsc_combined_check.py compares their gsc_dump:= files).
"""
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aigp_launch_common as common  # noqa: E402


def _ints(text):
    return [int(x) for x in text.replace(",", " ").split()]


def _setup(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)
    detector, gsc, mode, bundle = common.mode_and_bundle(context)
    # the recording's first FC record plays `lead_s` from now: the nodes are up by then
    scale = float(arg("time_scale") or 1.0)
    r = common.recorded_run(bundle, arg("run"), _ints(arg("box_ids")), _ints(arg("rc_tuning")), arg("sensor_flags"), arg("pid_profile"),
                            arg("lead_s"), first_frame=arg("first_frame"), time_scale=scale)
    replay, cam, log, rec_t0, t_start, st = r["replay"], r["cam"], r["log"], r["rec_t0"], r["t_start"], r["st"]
    if detector not in ("cpp", "learned"):
        raise RuntimeError("replay.launch.py: detector:=cpp|learned")
    if gsc and detector != "learned" and not mode:
        raise RuntimeError("replay.launch.py: gsc:=true needs detector:=learned (GSC owns the gates nearer than the main net's); "
                           "V3 + GSC is detector_mode:=v3_gsc")
    if arg("gsc_att") not in ("est", "log"):
        raise RuntimeError("replay.launch.py: gsc_att:=est|log")
    gx = dict(gsc_att_log=log, gsc_att_rec_t0=rec_t0, gsc_att_t_start=t_start) if arg("gsc_att") == "log" else {}
    vision = common.gate_nodes(context, bundle, detector, gsc, cam, st=st, gsc_extra=gx)
    return [replay] + vision + common.stack(bundle, context, use_sim_time=bool(st), **(dict(wall_per_sim_s=1.0 / scale) if st else {})) + [
        RegisterEventHandler(OnProcessExit(target_action=replay, on_exit=[EmitEvent(event=Shutdown(reason="the recording ended"))]))]


def generate_launch_description():
    return LaunchDescription(common.given_arguments() + common.arguments() + common.mode_arguments() + common.gsc_arguments() + [
        DeclareLaunchArgument("run", description="the recorded run's directory (flight.aigplog, camera.mkv)"),
        DeclareLaunchArgument("box_ids", default_value="", description="MSP_BOXIDS of the recorded FC"),
        DeclareLaunchArgument("rc_tuning", default_value="", description="MSP_RC_TUNING of the recorded FC"),
        DeclareLaunchArgument("sensor_flags", default_value="35"),
        DeclareLaunchArgument("pid_profile", default_value="0"),
        DeclareLaunchArgument("first_frame", default_value="-1", description="the camera frame the file begins at (-1: the run's meta.json)"),
        DeclareLaunchArgument("lead_s", default_value="4.0", description="s from the launch to the recording's first record"),
        DeclareLaunchArgument("gsc_att", default_value="est", description="GSC's attitude: est (the live estimator's /est/state, as flown) | "
                              "log (the recording's own est records: GSC's input no longer depends on the live estimator; for comparisons)"),
        DeclareLaunchArgument("time_scale", default_value="1.0", description="the recording at this x real time (< 1: every node on "
                              "log_replay_node's /clock; for deterministic comparisons, not a flight form)"),
        DeclareLaunchArgument("detector", default_value="cpp",
                              description="detector_mode:=none only (a mode sets it): cpp: vision_node (the C++ detector); learned: "
                                          "ml_vision_node (the camera and the main net, C++ / TensorRT, in one process)"),
        OpaqueFunction(function=_setup)])
