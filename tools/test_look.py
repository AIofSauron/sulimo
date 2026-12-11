#!/usr/bin/env python3
"""The look (the drone outside the cage, pointed at the course, before any flight): no board, no GPU, no ROS.

    python3 -m pytest -q tools/test_look.py

  - the no-arm guarantee: the look's graph (look_plan.graph) never has guidance_node / sequencer_node, its FC link is read_only or
    absent; look_node's source has no stick-command publisher; fc_link_node's read_only branch returns before the RC stream and the
    /cmd/sticks subscription are made; look.launch.py builds no common.stack (tools/ros2/test_fc_link_node.py holds the node itself to
    it on a fake FC: not one RC frame);
  - the argument plumbing: the run file look_eval makes per mode, the stand-ins (checked, never derived), mode_probe given the look's clip;
  - the table from canned outputs (a mode_probe verdict, look_rows.jsonl arrays): the numbers, the histogram, deterministic bytes;
  - the record: camera_video.json's first frame; the contact sheet's tiles chosen the same way every time;
  - the day-one fixes: the preflight's placement blocker, the push sending what the board's preflight and look_eval read.
"""
import json
import os
import re
import sys
import tempfile
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
LAUNCH = os.path.join(REPO, "ros2_ws", "src", "aigp_nodes", "launch")
SRC = os.path.join(REPO, "ros2_ws", "src", "aigp_nodes", "src")
sys.path.insert(0, HERE)
sys.path.insert(0, LAUNCH)

import look_eval as L  # noqa: E402
import look_plan as P  # noqa: E402
import preflight_day_one as pf  # noqa: E402


def _read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


# ------------------------------------------------------------------------------------------------ no-arm guarantee ----
@pytest.mark.parametrize("fc,replay", [("read_only", ""), ("none", ""), ("read_only", "/x/NNNN_look"), ("none", "/x/NNNN_look")])
def test_graph_never_commands_the_fc(fc, replay):
    g = P.graph(fc=fc, replay=replay)
    exes = [e for e, _ in g]
    assert not set(exes) & {"guidance_node", "sequencer_node", "sim_node"}
    assert exes[-1] == "look_node" and "logger_node" in exes and "estimator_node" in exes
    for e, extra in g:
        if e == "fc_link_node":
            assert extra == {"read_only": True}
    if replay:
        assert "fc_link_node" not in exes and exes[0] == "log_replay_node"        # no serial port: the recording's FC records
        assert dict(g)["look_node"]["abort_on_armed"] is False and dict(g)["look_node"]["source"] == "replay"
    else:
        assert ("fc_link_node" in exes) == (fc == "read_only")
        assert dict(g)["look_node"]["abort_on_armed"] is True and dict(g)["look_node"]["source"] == "live"
        assert dict(g)["look_node"]["fc"] == (fc == "read_only")


def test_replay_of_a_look_without_fc_records():
    """a look recorded with fc:=none has no FC records: its replay has no FC source at all (log_replay_node would have nothing to
    play and refuses such a log) and look_node is told there is no FC (it says so; it does not wait for an IMU)"""
    g = P.graph(fc="read_only", replay="/x/NNNN_look", replay_fc=False)
    exes = [e for e, _ in g]
    assert exes == ["logger_node", "estimator_node", "look_node"]
    assert dict(g)["look_node"] == dict(fc=False, abort_on_armed=False, source="replay")
    assert dict(P.graph(replay="/x/NNNN_look", replay_fc=True))["look_node"]["fc"] is True
    s = _read(os.path.join(LAUNCH, "aigp_launch_common.py"))
    rr = s[s.index("def recorded_run("):s.index("def bundle_node_params(")]
    assert "fc_optional=False" in rr and "if not fc_records and not fc_optional:" in rr    # replay.launch.py / bench_replay: still refused
    assert "replay = None" in rr and "if fc_records:" in rr
    lk = _read(os.path.join(LAUNCH, "look.launch.py"))
    assert "fc_optional=True" in lk and 'replay_fc=bool(r and r["fc_records"])' in lk


def _aigplog(path, topics):
    sys.path.insert(0, os.path.join(REPO, "onboard"))
    from topic_log import AsyncTopicLogger
    lg = AsyncTopicLogger(path)
    for i, (topic, fields, values) in enumerate(topics):
        lg.publish(topic, fields, values, timestamp_ns=1_000_000_000 + i * 33_000_000)
    lg.close()


def test_recording_records_and_notes():
    with tempfile.TemporaryDirectory() as d:
        cam = ("camera_frame", ("frame", "pts_ns"), (0, 0))
        _aigplog(os.path.join(d, "flight.aigplog"), [cam, ("event", ("kind", "text"), ("info", "x")), cam])
        rec = L.recording_records(d)
        assert rec == {"fc": False, "est": False}
        notes = L.recording_notes(rec)
        assert len(notes) == 2 and "fc:=none" in notes[0] and "not timed" in notes[1]
        rep = L.report([L.mode_entry("v3_gsc", None, ARRAYS, 5, why=L.NO_EST_WHY)], "laptop", d, {}, recording=rec)
        assert rep["notes"] == notes and rep["text"].endswith("NOTE: " + notes[1]) and rep["recording"] == rec
        assert rep["rows"][0]["verdict"].startswith("could not run: not timed: the look has no estimator state")
        _aigplog(os.path.join(d, "flight.aigplog"), [cam, ("fc_imu", ("ax",), (0.0,)), ("est", ("roll_deg",), (0.0,))])
        assert L.recording_records(d) == {"fc": True, "est": True} and L.recording_notes({"fc": True, "est": True}) == []
    assert "NOTE" not in L.report([], "x", "/l", {})["text"]                       # unknown recording: no notes


def test_probe_clip_takes_a_look_without_est_records_only_when_told():
    s = _read(os.path.join(HERE, "ros2", "probe_clip.py"))
    assert '"--no-est-ok"' in s and "if not est and not a.no_est_ok:" in s and '[float("nan")] * 6' in s
    assert 'os.path.join(run, "camera_video.json")' in s                          # a look's camera.mkv begins at ITS first frame
    src = _read(os.path.join(HERE, "look_eval.py"))
    assert '([] if rec["est"] else ["--no-est-ok"])' in src and 'elif mode not in pf.NO_GSC_MODES and not rec["est"]:' in src


def test_graph_refuses_an_unknown_fc():
    with pytest.raises(P.LookError):
        P.graph(fc="write")


def test_look_node_publishes_no_stick_command():
    s = _read(os.path.join(SRC, "look_node.cpp"))
    code = "\n".join(l.split("//")[0] for l in s.splitlines())          # the code, not the comments
    assert "/cmd/sticks" not in code and "StickCommand" not in code and "stick_command" not in code
    # the look's only publisher (EventPub's events aside) is the run's open and close; the control tick and the estimator's commands
    # (START_MAP ...) exist only for fuse_map, a piloted flight's REPLAY (look.launch.py piloted:=true), refused anywhere else
    pubs = re.findall(r'create_publisher<([^>]+)>\("([^"]+)"', code)
    assert pubs == [("msg::SequencerStatus", "/seq/status"), ("msg::EstimatorCommand", "/seq/est_cmd"), ("msg::RunCommand", "/seq/run")]
    ctor = code[code.index("LookNode() :"):code.index("~LookNode()")]
    gate = ctor.index("if (fuse_map_) {")
    assert 'if (source_ != "replay" || abort_on_armed_ || !fc_)' in ctor[gate:gate + 200] and "throw std::runtime_error" in ctor[gate:gate + 300]
    assert ctor.index("if (fuse_map_) {", gate + 1) < ctor.index('"/seq/status"') < ctor.index('"/seq/run"')
    assert 'declare_parameter<bool>("fuse_map", false)' in code                   # off unless the launch asks


def test_piloted_replay_graph():
    """piloted:=true: a recorded piloted flight replayed with the course fusion on; only a replay of a recording with FC records,
    the same graph (no guidance, no sequencer, no FC link), look_node told fuse_map"""
    g = P.graph(fc="read_only", replay="/x/0210_pilot", replay_fc=True, piloted=True)
    exes = [e for e, _ in g]
    assert exes == ["log_replay_node", "logger_node", "estimator_node", "look_node"]
    assert dict(g)["look_node"] == dict(fc=True, abort_on_armed=False, source="replay", fuse_map=True, run_name="piloted")
    assert "fuse_map" not in dict(P.graph(replay="/x/NNNN_look"))["look_node"]
    with pytest.raises(P.LookError):
        P.graph(fc="read_only", piloted=True)                                    # never live
    with pytest.raises(P.LookError):
        P.graph(fc="read_only", replay="/x/r", replay_fc=False, piloted=True)    # no IMU to replay
    lk = _read(os.path.join(LAUNCH, "look.launch.py"))
    assert 'DeclareLaunchArgument("piloted", default_value="false"' in lk and 'json.load(f)["seq"]["spawn_yaw_deg"]' in lk


def test_log_replay_reads_fields_by_name():
    """log_replay_node takes each FC record by field name, so a sysid_logger run (seq, rtt_ms first; acc_x.., roll_us..) plays"""
    s = _read(os.path.join(SRC, "log_replay_node.cpp"))
    assert "canonical(r.topic, r.fields, r.values, t)" in s
    for a, b in (('"ax", "acc_x"', '"gz", "gyro_z"'), ('"mode_flags", "flight_mode_flags"', '"amps", "current_a"'),
                 ('"alt_m", "altitude_m"', '"rtt_ms"')):
        assert a in s and b in s


def test_fc_link_read_only_branch_comes_first():
    s = _read(os.path.join(SRC, "fc_link_node.cpp"))
    ctor = s[s.index("FcLinkNode() :"):s.index("~FcLinkNode()")]
    ro = ctor.index("if (read_only_)")
    assert ro < ctor.index('create_subscription<msg::StickCommand>("/cmd/sticks"') and ro < ctor.index('"/seq/status"')
    assert "return;" in ctor[ro:ctor.index('create_subscription<msg::StickCommand>')]
    op = s[s.index("void open(const YAML::Node& c)"):s.index("void read_loop()")]
    assert op.index("if (read_only_)") < op.index("make_shared<fl::TxCore>") < op.index("make_unique<fl::TxThread>")
    assert "return;" in op[op.index("if (read_only_)"):op.index("make_shared<fl::TxCore>")]
    assert 'declare_parameter<bool>("read_only", false)' in s                 # the flight form is the default


def test_look_launch_builds_no_flight_stack():
    s = _read(os.path.join(LAUNCH, "look.launch.py"))
    code = "\n".join(l for l in s.splitlines() if not l.strip().startswith("#"))
    body = code[code.index("def _setup"):]
    assert "common.stack(" not in body and '"guidance_node"' not in body and '"sequencer_node"' not in body
    assert "look_plan.graph(" in body and "common.refuse_missing_engines(bundle)" in body
    assert 'DeclareLaunchArgument("fc", default_value="read_only"' in s


def test_camera_params():
    assert P.camera_params() == {"source": "gst", "record_video": True, "video_preroll_s": 0.0}
    assert P.camera_params(test_source=True) == {"source": "gst", "record_video": True, "video_preroll_s": 0.0, "test_source": True}
    assert P.camera_params(replay="/x") == {}
    s = _read(os.path.join(SRC, "image_source_node.cpp"))
    assert 'declare_parameter<bool>("record_video", false)' in s             # off unless the look asks


def test_first_frame_of_a_recording():
    with tempfile.TemporaryDirectory() as d:
        assert P.first_frame(d) == -1                                         # a Python-process run: its meta.json's
        json.dump({"first_frame": 1234, "frames": 10}, open(os.path.join(d, "camera_video.json"), "w"))
        assert P.first_frame(d) == 1234
        json.dump({"first_frame": None}, open(os.path.join(d, "camera_video.json"), "w"))
        with pytest.raises(P.LookError):
            P.first_frame(d)
    with tempfile.TemporaryDirectory() as d:                                  # a sysid_logger run (a piloted flight): meta.yaml
        meta = os.path.join(d, "meta.yaml")
        open(meta, "w").write("\n".join(["run:", "  host: gollum", "camera:", "  video: camera.mkv", "  video_first_frame: 7", ""]))
        assert P.first_frame(d) == 7
        open(meta, "w").write("camera: null" + chr(10))
        with pytest.raises(P.LookError):
            P.first_frame(d)
        with pytest.raises(P.LookError):
            P.check_recording(d)


# ------------------------------------------------------------------------------------------------ plumbing ----
def test_run_file_text_is_literal():
    t = L.run_file_text("gollum", "course", "/r")
    assert t == ("# tools/look_eval.py: the flight profile the look is judged with (never flown from here)\ndrone: gollum\n"
                 "profile: course\nconsole: all\nruns_dir: /r\n")
    sub = dict(planned=0.0, table="courses/pq1/traj_loop21_yaw_tilt00.csv", tilt=0.0)
    t2 = L.run_file_text("frodo", "course", "/r", sub, "/d/dump_all.txt")
    assert t2.endswith("fc_dump: /d/dump_all.txt\ncamera_tilt_planned_deg: 0\ncourse_se3_table: courses/pq1/traj_loop21_yaw_tilt00.csv\n"
                       "params:\n  DET_CAMERA_TILT_DEG: 0\n")
    assert "detector_mode" not in t2                                          # typed per mode, never written


def test_a_look_is_judged_at_the_tilt_it_was_recorded_with():
    """D1: the profile course tells the detectors 25 deg; day one's look is recorded with the camera 0 deg up"""
    with tempfile.TemporaryDirectory() as d:
        assert L.look_tilt(d, None) is None                                   # nothing recorded: the profile's, as before
        json.dump({"camera_tilt": {"planned_deg": 0.0}}, open(os.path.join(d, "bundle.json"), "w"))
        sub = L.look_tilt(d, None)
        assert (sub["planned"], sub["tilt"]) == (0.0, 0.0) and sub["table"].endswith("traj_loop21_yaw_tilt00.csv")
        assert "  DET_CAMERA_TILT_DEG: 0\n" in L.run_file_text("gollum", "course", "/r", sub)
        assert L.look_tilt(d, 25.0)["tilt"] == 25.0                           # typed wins
        with pytest.raises(ValueError):
            L.look_tilt(d, 7.0)                                               # no table for 7 deg: refused, not rounded


def test_standins_are_checked_not_derived():
    with tempfile.TemporaryDirectory() as d:
        json.dump({"args": {"drone": "frodo"}, "camera_pitch": {"file_deg": 0.0}}, open(os.path.join(d, "meta.json"), "w"))
        sub = L.standins_for(os.path.join(REPO, "tools", "replay", "preflight_standins.yaml"), d)
        assert (sub["drone"], sub["tilt"], sub["planned"]) == ("frodo", 0.0, 0.0)
        json.dump({"args": {"drone": "gollum"}}, open(os.path.join(d, "meta.json"), "w"))
        with pytest.raises(SystemExit):
            L.standins_for(os.path.join(REPO, "tools", "replay", "preflight_standins.yaml"), d)


def test_mode_probe_gets_the_looks_clip():
    with tempfile.TemporaryDirectory() as d:
        ws = os.path.join(d, "install", "setup.bash")
        os.makedirs(os.path.dirname(ws))
        open(ws, "w").close()
        a = types.SimpleNamespace(ws_setup=ws, probe_green_sms=0)
        cmd = pf.mode_probe_cmd(a, "v3_gsc", "/b.json", {}, "/v.json", d, clip="/look/clip.mkv")
        assert cmd[cmd.index("--clip") + 1] == "/look/clip.mkv" and cmd[cmd.index("--mode") + 1] == "v3_gsc"
        assert cmd[cmd.index("--camera-hz") + 1] == "30" and "--force" in cmd
        dflt = pf.mode_probe_cmd(a, "v3", "/b.json", {}, "/v.json", d)
        assert dflt[dflt.index("--clip") + 1] == os.path.join(pf.REPO, pf.PROBE_CLIP)    # the preflight's own call is unchanged


def test_cli_parses():
    with pytest.raises(SystemExit):
        L.main(["run"])                                                       # the look and --drone are required
    with pytest.raises(SystemExit):
        L.main(["bogus"])


# ------------------------------------------------------------------------------------------------ the table ----
VERDICT = {"pass": True, "reasons": [], "cached": False,
           "inputs": {"form": "one process (ml_gsc_node)", "power_mode": "25W", "device": "Orin"},
           "measurements": {"main": {"latency_ms": {"p50": 13.04, "p99": 18.96}, "processing_ms": {"p99": 17.2}, "processed_frac": 1.0,
                                     "presented": 300, "processed": 300, "instances": {"p50": 3.0, "p99": 9.0, "max": 14.0}},
                            "gsc": {"latency_ms": {"p50": 15.91, "p99": 24.72}, "solved_hz": 30.0}, "cpu": {"children_cores": 1.017}}}


def _arr(frame, sightings, gsc=False, lat=40.0):
    return {"cam_frame": frame, "lat_ms": lat, "gsc": gsc, "s": [dict(method=m, range=r, rt=rt, pos=[r, 0, 0], normal=None)
                                                                  for m, r, rt in sightings]}


ARRAYS = [_arr(0, [("v2+net", 3.0, True)]), _arr(1, []), _arr(2, [("v2+net", 12.0, True), ("v2+net", 25.0, False)], lat=60.0),
          _arr(2, [("amodal+gsc+k2", 1.5, True)], gsc=True), _arr(3, [("v2+net", 19.99, False)])]


def test_rows_summary_numbers():
    s = L.rows_summary(ARRAYS, camera_frames=5)
    assert (s["detector_frames"], s["frames_with_sighting"], s["sightings"], s["ranged_sightings"]) == (4, 3, 4, 2)
    assert s["processed_frac"] == 0.8 and s["sightings_per_frame_mean"] == 1.0 and s["sightings_per_frame_max"] == 2
    assert (s["gsc_frames"], s["gsc_rows"]) == (1, 1)
    assert s["range_bins"] == ["0-2 m", "2-4 m", "4-6 m", "6-8 m", "8-10 m", "10-14 m", "14-20 m", ">=20 m"]
    assert s["range_hist"]["ranged"] == [0, 1, 0, 0, 0, 1, 0, 0]
    assert s["range_hist"]["bearing"] == [0, 0, 0, 0, 0, 0, 1, 1]
    assert s["range_hist"]["gsc"] == [1, 0, 0, 0, 0, 0, 0, 0]
    assert s["graph_latency_ms"] == [40.0, 60.0] and s["methods"] == {"v2+net": 4}


def test_mode_entry_and_report_are_deterministic():
    e1 = L.mode_entry("ml_gsc", VERDICT, ARRAYS, 5)
    assert e1["survivors_per_frame"] == [3.0, 9.0, 14.0] and e1["keeps_up"] is True and e1["verdict"] == "keeps up"
    assert e1["primary_latency_ms"] == [13.0, 19.0] and e1["gsc_latency_ms"] == [15.9, 24.7] and e1["cpu_cores"] == 1.02
    e2 = L.mode_entry("v3", None, None, None, why="no clip")
    assert e2["verdict"].startswith("could not run") and e2["seen"] is None and e2["survivors_per_frame"] == [None, None, None]
    a = L.dumps(L.report([e1, e2], "laptop", "/look", {"frames": 300}))
    b = L.dumps(L.report([L.mode_entry("ml_gsc", json.loads(json.dumps(VERDICT)), list(ARRAYS), 5),
                          L.mode_entry("v3", None, None, None, why="no clip")], "laptop", "/look", {"frames": 300}))
    assert a == b
    rep = json.loads(a)
    assert rep["advisory"] is True and rep["fusion"].startswith("none")
    assert "ml_gsc" in rep["text"] and "13 / 19" in rep["text"] and "3/4" in rep["text"] and "ranged [0, 1, 0, 0, 0, 1, 0, 0]" in rep["text"]


def test_clip_first_and_tiles():
    with tempfile.TemporaryDirectory() as d:
        assert L.clip_first(d, 10) is None                                    # no live rows: probe_clip decides
        json.dump({"first_frame": 100}, open(os.path.join(d, "camera_video.json"), "w"))
        with open(os.path.join(d, "look_rows.jsonl"), "w") as f:
            f.write(json.dumps({"meta": {}}) + "\n")
            for k in (100, 150, 151, 152, 153, 400):
                f.write(json.dumps(_arr(k, [("v2+net", 5.0, True)])) + "\n")
            f.write(json.dumps(_arr(160, [("amodal+gsc", 1.0, True)], gsc=True)) + "\n")     # GSC rows do not pick the window
        assert L.clip_first(d, 10) == 50
    t = L.pick_tiles({"v3": set(range(0, 100, 2)), "ml_gsc": set(range(1, 100, 2))}, 5)
    assert t == [0, 25, 50, 74, 99] and t == L.pick_tiles({"ml_gsc": set(range(1, 100, 2)), "v3": set(range(0, 100, 2))}, 5)
    assert L.pick_tiles({"v3": {3, 1}}, 5) == [1, 3] and L.pick_tiles({}, 5) == []


# ------------------------------------------------------------------------------------------------ day-one fixes ----
def test_placement_blocker_is_only_angle():
    assert pf.PLACEMENT_BLOCKERS == ("ANGLE",)
    src = _read(os.path.join(HERE, "preflight_day_one.py"))
    assert 'problems.append(f"arming blockers: {[b for b in blockers if b not in PLACEMENT_BLOCKERS]}")' in src


def test_push_sends_what_the_board_reads():
    s = _read(os.path.join(REPO, "sync-drone.sh"))
    push = s[s.index("send_files \"~\" tools/fetch_models.sh"):]
    push = push[:push.index("||")]
    for f in ("tools/preflight_day_one.py", "tools/replay/preflight_standins.yaml", "tools/look_eval.py"):
        assert f in push, f


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
