"""The stack against Gazebo Harmonic (stage R3): the simulator node flies the plant and replaces
the FC link; Gazebo renders the course from the plant's pose; the picture goes through the real
detector.

    ros2 launch aigp_nodes gazebo.launch.py args:="--fake --profile gazebo --runs-dir /tmp/runs"

    sim_node (vision:=none)   the plant, the fake FC, the scripted pilot; /sim/truth. The drone is
                              Gollum unless args names another (drone:=), so the plant is its
                              quadcopter (tools/ros2/plant/gollum.yaml, native/sim/quad_plant.hpp)
    gz_pose.py                /sim/truth -> Gazebo's set_pose for the `drone` model
    gz sim (server only)      the world tools/ros2/gazebo_world.py makes from the bundle: the map's
                              gates, the drone's camera with the detector's intrinsics
    ros_gz_bridge             Gazebo's clock
    the gate path             the detector mode's nodes (aigp_launch_common.gate_nodes: ml_gsc_node by
                              default, vision_node under detector_mode:=none), the image source in
                              them on Gazebo's pictures (source:=gz: the picture off Gazebo's own
                              transport; each picture's capture time from Gazebo's clock, on the
                              session clock; with a calibrated camera the pinhole render distorted
                              into the sensor's picture, distort_map:=, gazebo_world.py)
    estimator, guidance, sequencer, logger

`fc:=betaflight sitl_dir:=DIR`: a real Betaflight (its SITL build) flies the plant, with the real
fc_link_node on its MSP port, as in sim.launch.py (whose docstring has the setup).

`look:=venue` (the default since 2026-10-10) dresses the course as 0185's venue: the gate as a PBR
mesh with the measured print, the venue's floor colour, light and backdrop (gazebo_world.py,
tools/ros2/venue/, docs/architecture/ros2.md); `look:=plain` is the world before: red boxes,
bright and shadowless.

`gui:=true` opens Gazebo's window as well. The server renders off screen (--headless-rendering),
which needs a GPU that EGL can reach. `record_dir:=DIR` writes every relayed picture there (the
sensor's picture, before the tap's halving), as PNG with its stamps in the name.

`image:=gz` (the default) takes the picture straight off Gazebo's transport; `image:=bridge`
through ros_gz_image and DDS (source:=topic), as until 2026-10-09: the calibrated camera's 2230 x
1272 render arrives through it at about 6 a second of the 30 rendered (WSL2, FastDDS's default
transports), through Gazebo's transport at all 30.

`stage:=true` puts THE CAMERA STAGE between Gazebo and the detector (image_source_node stage:=,
native/sim_camera, docs/architecture/ros2.md "The camera stage"): Gazebo renders a wider global-
shutter pinhole and the relay makes the drone camera's picture of it -- the lens, the rolling
shutter (`stage_readout_ms`, default 9.8), the exposure (`stage_exposure_ms`, default 2: the flown pin; 3.5 for part of 2026-12-06,
0.1 before 2026-10-18), the sensor (noise, PSF, tone, chroma, 4:2:0; `stage_sensor:=false` without) and match flight sharpness
(`stage_match_flight_sharpness`, default true for every drone: real flight frames lose sharpness beyond what motion blur explains,
cause unknown; this setting makes the sim's frames as sharp as real flight frames (fitted on flight 0135,
tools/ros2/plant/flight_sharpness_fit.json; camera_stage.hpp FlightSharpness). It is separate from motion blur, which the stage
models from the camera's motion during the exposure. Off only by `stage_match_flight_sharpness:=false`; on with the fit file
missing, or with `stage_sensor:=false`, the launch refuses; the effective setting is printed and recorded in the bundle's
launch_settings) -- moved by the plant's own
body rates and velocity, and stamps it with the plant's time of the pose Gazebo rendered. Needs
`image:=gz` and a CUDA device. `stage:=false` (the default) is the world before: the lens alone, the
picture stamped by Gazebo's clock.

`detector:=` picks the detector only under `detector_mode:=none` (a mode sets it, and refuses a `detector:=` that disagrees):
`detector:=cpp` (the default) is vision_node, the C++ detector in the camera's process; `detector:=learned` is ml_vision_node, the
camera and the main net (the network on TensorRT and v2's publish chain, C++) in one process, for a bundle flown with
`--gate-detector learned`.

`detector_mode:=v3|v3_gsc|ml_gsc|ml|v1pv2_gsc` picks the gate nodes and their fusion in one switch (aigp_launch_common.py has the
table; GSC is gsc_node (C++ / CUDA) beside the detector, or inside ml_gsc_node, `gsc_onnx:=` / `gsc_stats:=` as in replay.launch.py). The default (2026-11-12) is
ml_gsc as one process with GSC on qb INT8; the profile's `launch:` (onboard/seqlib/launch_keys.py) or a typed argument changes it,
and `detector_mode:=none` (empty means the same) is the graph as before. The main net runs on TensorRT in C++ (`net_engine:=` another engine).

The GPU Gazebo renders on under WSL is `gpu:` of the committed tools/ros2/gz_child.yaml: Mesa's D3D12 driver takes the first Windows
adapter whose name contains it (MESA_D3D12_DEFAULT_ADAPTER_NAME, given to the gz process alone, from that file, and printed at launch).
Without it a laptop with two GPUs renders on Windows' default adapter, which here was the integrated one (`~/.gz/rendering/ogre2.log`
names the device). Off WSL the variable is not read. There is no launch argument for it: a different GPU is a commit of the file.
"""
import os
import subprocess
import sys
import tempfile

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aigp_launch_common as common  # noqa: E402


def _setup(context):
    detector, gsc, mode, bundle = common.mode_and_bundle(context, default_drone=LaunchConfiguration("drone").perform(context))
    repo = common.repo_dir()
    bundle = common.note_launch_setting(context, bundle, "sim_default_drone", common.lr_entry(
        LaunchConfiguration("drone").perform(context), "gazebo.launch.py drone:= (sim only; used only when args:= names no --drone)"))
    fd, world = tempfile.mkstemp(prefix="aigp_course_", suffix=".sdf")
    os.close(fd)
    dmap = world[:-4] + ".distort.bin"        # written only for a calibrated camera
    via_gz = LaunchConfiguration("image").perform(context) == "gz"
    stage = LaunchConfiguration("stage").perform(context).lower() in ("1", "true", "yes")
    if stage and not via_gz:
        raise RuntimeError("gazebo.launch.py: stage:=true needs image:=gz (the stage reads Gazebo's rendered pose off its transport)")
    sfile = world[:-4] + ".stage.json"
    # world_map:= (2026-12-06): the WORLD's gates -- Gazebo's frames and the plant's strikes -- from this course map instead of the
    # bundle's (the map the estimator flies): a walked map tested on the course it was walked from, or a run on a moved course flown
    # with PQ1's map. Only gazebo_world.py and sim_node get the world's copy of the bundle; every other node the run's own. Recorded.
    wmap = os.path.expanduser(LaunchConfiguration("world_map").perform(context).strip())
    world_bundle = bundle
    if wmap:
        import json as _jw
        with open(wmap, encoding="utf-8") as _f:
            _rows = [g for g in _jw.load(_f)["gates"] if g["lap"] == 0]
        with open(bundle, encoding="utf-8") as _f:
            _wb = _jw.load(_f)
        _wb["est"]["gates"] = [dict(gate_id=int(g["gate_id"]), label=str(g["lap_gate"]), p=[float(x) for x in g["opening_centre_ned"]],
                                    axis=[float(x) / sum(float(y) ** 2 for y in g["through_axis_ned"]) ** 0.5 for x in g["through_axis_ned"]])
                               for g in _rows]
        world_bundle = world[:-4] + ".world_bundle.json"
        with open(world_bundle, "w", encoding="utf-8") as _f:
            _jw.dump(_wb, _f)
        bundle = common.note_launch_setting(context, bundle, "world_map", common.file_record(os.path.abspath(wmap),
                                            "gazebo.launch.py world_map:= (the world's gates: Gazebo and the plant's strikes)"))
    cmd = ["python3", "-s", os.path.join(repo, "tools", "ros2", "gazebo_world.py"), "--bundle", world_bundle, "--out", world,
           "--distort-map", dmap, "--look", LaunchConfiguration("look").perform(context)]
    sharp = LaunchConfiguration("stage_match_flight_sharpness").perform(context).lower() in ("1", "true", "yes")
    if stage:
        if sharp and LaunchConfiguration("stage_sensor").perform(context).lower() not in ("1", "true", "yes"):
            raise RuntimeError("gazebo.launch.py: stage_match_flight_sharpness is on (the default) but stage_sensor:=false leaves no "
                               "sensor model to apply it in: pass stage_match_flight_sharpness:=false too")
        cmd += ["--stage", sfile, "--stage-match-flight-sharpness", "true" if sharp else "false"]
    subprocess.run(cmd, check=True, cwd=repo)
    # the distortion map: requested when the bundle's camera is calibrated (gazebo_world.py's sidecar says so); a requested map that is
    # not there is an error, never an undistorted picture. Recorded (path, sha256) in launch_settings either way
    import json as _j
    with open(dmap + ".json", encoding="utf-8") as _f:
        dreq = _j.load(_f)
    if dreq["requested"] and not os.path.isfile(dmap):
        raise RuntimeError(f"gazebo.launch.py: the calibrated camera needs its distortion map and {dmap} is not there ({dreq['why']})")
    bundle = common.note_launch_setting(context, bundle, "distort_map", common.file_record(dmap if dreq["requested"] else None, dreq["why"]))
    # match flight sharpness (camera_stage.py): one setting for every drone, recorded (on: the fit's path and sha256) and printed
    fit = os.path.join(repo, "tools", "ros2", "plant", "flight_sharpness_fit.json")
    why = ("gazebo.launch.py stage_match_flight_sharpness:=" + ("true" if sharp else "false") if stage
           else "stage:=false: no camera stage, nothing to apply it in")
    bundle = common.note_launch_setting(context, bundle, "stage_match_flight_sharpness",
                                        common.file_record(fit, why) if stage and sharp else common.lr_entry(False, why))
    print("[aigp launch] stage_match_flight_sharpness: " + (f"ON ({fit})" if stage and sharp else f"OFF ({why})"), flush=True)
    # The bundle's sim.real_time_factor below 1 (fly_milestone.sh RTF=): Gazebo is paced at it (gazebo_world.py), and so is
    # the rest of the graph -- sim_node's clock runs at that factor and is /clock, every other C++ node and the image source
    # run with use_sim_time, and Gazebo's own clock moves to /gz_clock (the image source's render-time tie-break). A
    # detector slower than real time then keeps, in the graph's time, its wall latency x the factor.
    import json as _json
    rtf = float(_json.load(open(bundle, encoding="utf-8")).get("sim", {}).get("real_time_factor", 1.0))
    # lockstep:=true: the SITL's lockstep build, sim_node the clock (the plant's time as /clock) and the FC link; the
    # graph on /clock as when paced, at real_time_factor x real time at most (sim_node lockstep, native/sim/bf_sitl.hpp)
    lockstep = LaunchConfiguration("lockstep").perform(context).lower() in ("1", "true", "yes")
    paced = rtf < 1.0 or lockstep
    st = dict(use_sim_time=True) if paced else {}
    vision = dict(**st, bundle=bundle, source="gz" if via_gz else "topic", image_topic="/sim/camera/image_raw",
                  distort_map=dmap if dreq["requested"] else "",
                  record_dir=LaunchConfiguration("record_dir").perform(context),
                  record_tap=LaunchConfiguration("record_tap").perform(context).lower() in ("1", "true", "yes"))
    if paced:
        vision.update(clock_topic="/gz_clock")
    if lockstep:                                       # the detector's latency in the graph's time: the board's (gate_detector_node)
        vision.update(hold_s=0.10)
    if stage:
        vision.update(stage=sfile, stage_sensor=LaunchConfiguration("stage_sensor").perform(context).lower() in ("1", "true", "yes"),
                      stage_match_flight_sharpness=sharp,
                      stage_seed=int(LaunchConfiguration("stage_seed").perform(context)),
                      stage_csv=os.path.expanduser(LaunchConfiguration("stage_csv").perform(context)),
                      stage_queue=int(LaunchConfiguration("stage_queue").perform(context)))
        for k in ("stage_readout_ms", "stage_exposure_ms"):
            v = LaunchConfiguration(k).perform(context)
            if v:
                vision[k] = float(v)
    gui = LaunchConfiguration("gui").perform(context).lower() in ("1", "true", "yes")
    gz = ["gz", "sim", "-r", world] if gui else ["gz", "sim", "-s", "-r", "--headless-rendering", world]
    import yaml
    with open(os.path.join(common.repo_dir(), "tools", "ros2", "gz_child.yaml"), encoding="utf-8") as f:    # the gz child's committed environment
        gz_env = {"MESA_D3D12_DEFAULT_ADAPTER_NAME": yaml.safe_load(f)["gpu"]}
    iso = common.isolation_env(bundle)                  # the bundle's ros slot (tools/ros2/sim_isolation.yaml): domain, gz partition, Fast DDS ports
    gz_env = dict(gz_env, **(iso or {}))
    print(f"[aigp launch] gz child environment (tools/ros2/gz_child.yaml and the bundle's ros slot): {gz_env}", flush=True)
    image = [] if via_gz else [Node(package="ros_gz_image", executable="image_bridge", arguments=["/sim/camera/image_raw"],
                                    output="screen", additional_env=iso)]
    vision_nodes = common.gate_nodes(context, bundle, detector, gsc, vision, st=st)
    sim_kw = dict(vision="none", truth_hz=float(LaunchConfiguration("truth_hz").perform(context)),
                  plant_hz=float(LaunchConfiguration("plant_hz").perform(context)),
                  seed=int(LaunchConfiguration("seed").perform(context)),
                  disturbance=LaunchConfiguration("disturbance").perform(context),
                  start_ned=[float(x) for x in LaunchConfiguration("start_ned").perform(context).split(",")],
                  start_yaw_deg=float(LaunchConfiguration("start_yaw_deg").perform(context)),
                  **(dict(time_scale=rtf) if paced else {}))
    fc = LaunchConfiguration("fc").perform(context)
    if fc not in ("model", "betaflight"):
        raise RuntimeError("gazebo.launch.py: fc:=model|betaflight")
    if lockstep and fc != "betaflight":
        raise RuntimeError("gazebo.launch.py: lockstep:=true is Betaflight's lockstep SITL (fc:=betaflight)")
    if paced and fc == "betaflight" and not lockstep:
        # the SITL and fc_link_node keep wall time while the graph would run on /clock: the stall guard, the
        # estimate's age and the ESKF's rewind would compare two clocks, and the FC would outrun the plant
        raise RuntimeError(f"gazebo.launch.py: sim.real_time_factor {rtf:g} with fc:=betaflight: the SITL runs in wall "
                           "time, so the graph must too (real_time_factor 1)")
    if lockstep:                                       # sim_node steps the SITL and is its MSP link
        sim = common.betaflight_sitl(context) + [
            common.node("sim_node", world_bundle, fc="betaflight", lockstep=True, sitl_uart=int(LaunchConfiguration("sitl_uart").perform(context)),
                        plant_file=os.path.expanduser(LaunchConfiguration("plant_file").perform(context)), **sim_kw)]
    elif fc == "betaflight":                           # a real Betaflight flies the plant; fc_link_node talks MSP to it
        sim = common.betaflight_sitl(context) + [
            common.node("fc_link_node", bundle, port=common.sitl_msp_port(context)),
            common.node("sim_node", world_bundle, fc="betaflight",
                        plant_file=os.path.expanduser(LaunchConfiguration("plant_file").perform(context)), **sim_kw)]
    else:
        sim = [common.node("sim_node", world_bundle, **sim_kw)]
    return sim + [
        ExecuteProcess(cmd=gz, output="screen", additional_env=gz_env),
        *image,
        # Gazebo's clock: the image source turns each picture's simulated stamp into its session time with it
        Node(package="ros_gz_bridge", executable="parameter_bridge", arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"],
             remappings=[("/clock", "/gz_clock")] if paced else [], output="screen", additional_env=iso),
        Node(package="aigp_nodes", executable="gz_pose.py", output="screen", additional_env=iso),
        *vision_nodes,
    ] + common.stack(bundle, context, use_sim_time=paced, **(dict(wall_per_sim_s=1.0 / rtf) if paced else {}))


def generate_launch_description():
    return LaunchDescription(common.given_arguments() + common.arguments() + common.betaflight_arguments() + [
        DeclareLaunchArgument("gui", default_value="false", description="open Gazebo's window too"),
        DeclareLaunchArgument("lockstep", default_value="false",
                              description="fc:=betaflight with the SITL's lockstep build (sitl:=, sitl_dir:= its): sim_node is the "
                                          "clock and the FC link, the graph on /clock at sim.real_time_factor x real time at most"),
        DeclareLaunchArgument("image", default_value="gz", choices=["gz", "bridge"],
                              description="the picture off Gazebo's transport (gz) or through ros_gz_image (bridge)"),
        DeclareLaunchArgument("record_dir", default_value="",
                              description="write every relayed picture (the distorted sensor picture) here as PNG, the stamps in the name"),
        DeclareLaunchArgument("record_tap", default_value="false",
                              description="record_dir: the detector's tap picture (after the resize) instead of the sensor's"),
        DeclareLaunchArgument("look", default_value="venue", choices=["venue", "plain"],
                              description="venue: the measured gates, light and backdrop (tools/ros2/venue/); plain: red boxes"),
        DeclareLaunchArgument("detector", default_value="cpp", choices=["cpp", "learned"],
                              description="detector_mode:=none only (a mode sets it): cpp: vision_node (the C++ detector); learned: "
                                          "ml_vision_node (the camera and the main net, C++ / TensorRT, in one process)"),
        *common.mode_arguments(), *common.gsc_arguments(),
        DeclareLaunchArgument("stage", default_value="false",
                              description="the camera stage: rolling shutter, exposure and sensor on the lens, the plant's stamp"),
        DeclareLaunchArgument("stage_readout_ms", default_value="", description="the stage's readout (empty: the stage file's, 9.8)"),
        DeclareLaunchArgument("stage_exposure_ms", default_value="", description="the stage's exposure (empty: the stage file's, 2 ms: the flown pin)"),
        DeclareLaunchArgument("stage_sensor", default_value="true", description="the stage's sensor model (noise, PSF, tone, chroma, 4:2:0)"),
        DeclareLaunchArgument("stage_match_flight_sharpness", default_value="true",
                              description="every drone: real flight frames lose sharpness beyond what motion blur explains, cause unknown; "
                                          "this makes the sim's frames as sharp as real flight frames (fitted on flight 0135, "
                                          "tools/ros2/plant/flight_sharpness_fit.json; missing: the launch refuses). Separate from motion "
                                          "blur, which the stage models from the camera's motion during the exposure"),
        DeclareLaunchArgument("stage_seed", default_value="0", description="the stage's sensor noise seed (and match flight sharpness's draw)"),
        DeclareLaunchArgument("stage_queue", default_value="1", description="pictures the stage holds while busy (1: the newest only)"),
        DeclareLaunchArgument("stage_csv", default_value="", description="the stage's per-picture CSV, its hops' times (timing.py)"),
        DeclareLaunchArgument("truth_hz", default_value="50.0",
                              description="sim_node's /sim/truth a second: Gazebo's pose and the stage's motion samples "
                                          "(the racing line wants 250, as racing.launch.py flies it)"),
        DeclareLaunchArgument("plant_hz", default_value="0.0",
                              description="sim_node's /sim/plant a second (0: off; 200 for tools/sim_racing's judge)"),
        DeclareLaunchArgument("seed", default_value="0", description="sim_node's noise seed (its IMU and attitude noise)"),
        DeclareLaunchArgument("world_map", default_value="", description="a course map whose gates the WORLD has (Gazebo's frames and "
                              "the plant's strikes) instead of the bundle's: a walked map tested on its moved course (default: the bundle's)"),
        DeclareLaunchArgument("disturbance", default_value="",
                              description="a named set of measured disturbances from the plant file (gollum.yaml disturbance_sets), all together; empty: none"),
        DeclareLaunchArgument("start_ned", default_value="0,0,0", description="the plant's start on the pad, n,e,d m"),
        DeclareLaunchArgument("start_yaw_deg", default_value="0.0", description="the plant's heading at the start, deg"),
        DeclareLaunchArgument("drone", default_value="gollum",
                              description="the drone flown when args names none: its plant file makes the simulator a quadcopter"),
        OpaqueFunction(function=_setup)])
