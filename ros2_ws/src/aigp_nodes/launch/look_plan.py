"""The LOOK's graph, as data (look.launch.py builds its nodes from this; tools/test_look.py tests it without ROS).

The look (2026-11-23): before the first flight the drone is held or set outside the cage netting, pointed in at the course. Nothing
flies, the drone is not on the start pad and its pose against the course map is unknown. The look records the raw camera
(camera.mkv, the camera's own encoded stream at its flight settings) and the live detector's output (look_rows.jsonl), with the FC
link read-only or absent, and runs the same graph over a recorded look (`replay`) so each detector mode can be judged on the
venue's own frames (tools/look_eval.py).

What it never contains: guidance_node, sequencer_node (nothing computes or sends a stick command), and fc_link_node only with
read_only:=true (no RC stream: MSP requests only). look_node publishes no stick command. The estimator's map fusion is never
started (no course pose), so no row is fused.

fc:=none (no FC process): there is no IMU, and the estimator publishes /est/state only on an IMU sample, so there is NO /est/state at
all (not a level one): GSC has no attitude and every group abstains ("no-attitude"), and the detectors have no level frame (V3's
upright prior and level frame are off). Nothing stands in for it. A replay of such a look is the same graph: no FC source, no
/est/state (tools/look_eval.py says so and does not time GSC on it).

piloted (a REPLAY only, 2026-11-25): a piloted flight recorded by onboard/sysid_logger.py replayed with the course fusion ON, for its
velocity (tools/sysid/piloted_velocity.py). The same graph (still no guidance_node, no sequencer_node, nothing that commands the FC);
look_node is told fuse_map: it starts the fusion on the pad after the seed and stands in for the sequencer's tick and liftoff rule
(look_node.cpp). The seed's yaw is then the run file's spawn yaw (the pad's heading, as a flight's), not the look's stand-in.
"""
import json
import os

FC_MODES = ("read_only", "none")
# executables a look may never start: they command the FC
FORBIDDEN = ("guidance_node", "sequencer_node", "sim_node")

# log_replay_node's FC facts in a replay of a look (MSP_BOXIDS, MSP_RC_TUNING, sensor flags, PID profile): FIXED stand-ins. Nothing in
# the look's graph reads them (no sequencer: no PREFLIGHT, no mode check); log_replay_node needs some. Betaflight's permanent box ids
# ARM 0, ANGLE 1, HORIZON 2, BEEPER 13, MSP OVERRIDE 50 and a plain rate profile (tools/ros2/test_fc_link_node.py's fake FC).
REPLAY_FC = dict(box_ids=[0, 1, 2, 13, 50],
                 rc_tuning=[55, 0, 75, 75, 70, 0, 54, 68, 114, 6, 0, 57, 55, 0, 0, 100, 206, 7, 206, 7, 206, 7, 0],
                 sensor_flags=35, pid_profile=0)


class LookError(ValueError):
    pass


def graph(fc="read_only", replay="", replay_fc=True, piloted=False):
    """[(executable, extra_params)] of the look's non-detector nodes, in start order; the gate nodes (the run's detector mode) are
    added by the launch between the FC source and the logger. `fc`: read_only (the FC link, MSP requests only) | none (no FC
    process: no IMU, so the estimator publishes no /est/state). `replay`: a recorded look's directory -- log_replay_node plays its
    FC records in place of the FC link (no serial port is opened), the camera is its camera.mkv. `replay_fc`: whether the recording
    HAS FC records (aigp_launch_common.recording_start); a look recorded with fc:=none has none, and its replay is that graph
    again: no FC source at all (log_replay_node would have nothing to play), look_node told there is no FC. `piloted`: a piloted
    flight's replay with the course fusion on (look_node fuse_map); refused live and on a recording without FC records."""
    if fc not in FC_MODES:
        raise LookError(f"look: fc:={fc}: {' | '.join(FC_MODES)}")
    if piloted and not replay:
        raise LookError("look: piloted:=true replays a recorded piloted flight (replay:=DIR); it is never live")
    if piloted and not replay_fc:
        raise LookError("look: piloted:=true needs the recording's FC records (its IMU): this recording has none")
    nodes = []
    if replay:
        if replay_fc:
            nodes.append(("log_replay_node", {}))
    elif fc == "read_only":
        nodes.append(("fc_link_node", dict(read_only=True)))
    has_fc = bool(replay_fc) if replay else fc == "read_only"
    nodes += [("logger_node", {}), ("estimator_node", {}),
              ("look_node", dict(fc=has_fc, abort_on_armed=not replay, source="replay" if replay else "live",
                                 **(dict(fuse_map=True, run_name="piloted") if piloted else {})))]
    assert not [n for n, _ in nodes if n in FORBIDDEN]
    return nodes


def camera_params(replay="", test_source=False):
    """the camera's own parameters (beside the bundle): live, the GStreamer camera with camera.mkv written into the run
    (record_video, from its open: look_node's log starts there too, not a flight's preroll_s before); a replay's are recorded_run()'s (the recording's camera.mkv). `test_source`: GStreamer's videotestsrc in place
    of the Argus camera (a laptop rehearsal of the live look's recording path; never on the drone)"""
    if replay:
        return {}
    return dict(source="gst", record_video=True, video_preroll_s=0.0, **(dict(test_source=True) if test_source else {}))


def first_frame(run_dir):
    """the camera frame the recording's camera.mkv begins at: camera_video.json's (a look, image_source_node record_video), else
    meta.yaml's camera.video_first_frame (onboard/sysid_logger.py, a piloted flight), else -1 (the run's meta.json
    video.first_frame: a recording of the Python flight process)"""
    p = os.path.join(run_dir, "camera_video.json")
    if os.path.isfile(p):
        with open(p, encoding="utf-8") as f:
            v = json.load(f).get("first_frame")
        if v is None:
            raise LookError(f"{p}: no first_frame (the camera wrote no frame into the run)")
        return int(v)
    p = os.path.join(run_dir, "meta.yaml")
    if os.path.isfile(p) and not os.path.isfile(os.path.join(run_dir, "meta.json")):
        import yaml
        with open(p, encoding="utf-8") as f:
            v = ((yaml.safe_load(f) or {}).get("camera") or {}).get("video_first_frame")
        if v is None:
            raise LookError(f"{p}: no camera.video_first_frame (sysid_logger wrote no video into the run)")
        return int(v)
    return -1


def check_recording(run_dir):
    """a recorded look (or any run) the replay can play: flight.aigplog with FC records, camera.mkv"""
    run_dir = os.path.abspath(os.path.expanduser(run_dir))
    for f in ("flight.aigplog", "camera.mkv"):
        if not os.path.isfile(os.path.join(run_dir, f)):
            raise LookError(f"look replay: {run_dir} has no {f}")
    return run_dir
