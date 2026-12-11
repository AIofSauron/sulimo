"""The drone launch's quiet console (ros2_ws/src/aigp_nodes/launch/quiet_console.py): what a run prints, from the lines its processes write.

    python -m pytest tools/ros2/test_quiet_console.py
"""
import logging
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "ros2_ws", "src", "aigp_nodes", "launch"))
import quiet_console as qc  # noqa: E402


def ev(kind, detail="", t=12.345):
    """a line as the logger echoes an event (native/logging/topic_log.cpp FlightLog::event)"""
    return "%10.3f %-14s %s" % (t, kind, detail)


def console(lines, clock=None):
    out = []
    c = qc.QuietConsole(out.append, clock or (lambda: 0.0))
    for x in lines:
        c.line(x)
    return out


# a two-lap flight, as the stack logs it
FLIGHT = [
    ev("info", "FC link open on /dev/ttyTHS1; RC stream started at 200 Hz"), ev("phase", "PREFLIGHT"),
    ev("check", "PASS MSP link: 165 replies, 0 timeouts, error None"),
    ev("check", "FAIL camera: no camera frames: the camera node is still starting"), ev("verdict", "not ready: ['camera']"),
    ev("check", "PASS camera: 30 frames in 1 s (want 30)"), ev("verdict", "READY"),
    ev("phase", "WAIT_ARM  (ready: the pilot arms on the transmitter)"),
    ev("verdict_at_arm", "PASS camera: 30 frames in 1 s (want 30)"),
    ev("logging_started", "/home/jetson/flightlogs/0091_auto: pre-roll 3926 records over 10.0 s"),
    ev("phase", "ARMED_IDLE  (armed by the pilot; the override switch engages; the ESKF's ZUPT runs on the pad until TAKEOFF)"),
    ev("engage", "override on for 0.50 s; FC echoes the MSP roll+pitch+yaw+throttle; z_up -0.00 m"),
    ev("phase", "RAMP  (engaged by the pilot's override switch)"),
    ev("warn", "holding the idle: measuring the camera pitch on gate 1 (15 frames)"),
    ev("start_pose", "OK: gate 1 at 7.6 m"), ev("phase", "TAKEOFF"), ev("liftoff", "z_up 0.10 m"), ev("phase", "HOVER"),
    ev("phase", "COURSE"), ev("yaw_gate", "the nose on gate 2"), ev("lap", "1: 12.41 s"), ev("lap", "2: 12.35 s"),
    ev("phase", "LAND  (stop reached at s 269.6 m, 23 gate(s) counted (high))"), ev("phase", "SETTLE  (touchdown)"),
    ev("phase", "WAIT_DISARM  (throttle down to idle at 0.5/s)"), ev("phase", "WAIT_CLOSE  (pilot disarmed)"),
    ev("logging_stopped", ""), "run saved: /home/jetson/flightlogs/0091_auto (123456 records, dropped 0)",
]


def test_a_good_flight_says_only_what_is_done():
    assert console(FLIGHT) == [
        "preflight    NOT READY: camera: no camera frames: the camera node is still starting",
        "preflight    PASS, arm now",
        "armed        done: override on to engage",
        "engaged      done",
        "WARNING      holding the idle: measuring the camera pitch on gate 1 (15 frames)",
        "takeoff      done",
        "lap 1        12.41 s",
        "lap 2        12.35 s",
        "course       done",
        "landed       done: disarm now",
        "log          saved 0091_auto",
    ]


@pytest.mark.parametrize("line, want", [
    (ev("KILL", "tilt 85 deg > 75.0"), "ERROR        KILL: tilt 85 deg > 75.0"),
    (ev("ERROR", "gsc_node has ended: no more GSC rows"), "ERROR        gsc_node has ended: no more GSC rows"),
    (ev("FAIL", "not engaging: battery low. Flip override off and on to retry"),
     "ERROR        not engaging: battery low. Flip override off and on to retry"),
    (ev("FAIL", "#####  START POSE CHECK FAILED -- NOT TAKING OFF"), "ERROR        START POSE CHECK FAILED -- NOT TAKING OFF"),
    (ev("FAIL", "#" * 96), None),
    (ev("camera_failed", "no frame for 1 s: starting it again"), "ERROR        camera: no frame for 1 s: starting it again"),
    (ev("verdict_at_arm", "FAIL battery: 20.1 V"), "ERROR        armed with a failed check: battery: 20.1 V"),
    (ev("check", "WARN rates: not the planned ones"), "WARNING      rates: not the planned ones"),
    (ev("fence", "DRY RUN, would have landed: outside the fence"), "WARNING      DRY RUN, would have landed: outside the fence"),
    (ev("phase", "LAND  (above the ceiling: z_up 5.64 m)"), "ERROR        landing: above the ceiling: z_up 5.64 m"),
    (ev("phase", "SETTLE  (NO START POSE from gate 1: not taking off)"), "ERROR        NO START POSE from gate 1: not taking off"),
    (ev("phase", "HANDBACK  (override off: the pilot has the sticks)"), "handback     override off: the pilot has the sticks"),
    ("\x1b[33m[WARN] [1733800000.123456789] [estimator]: late row\x1b[0m\r", "WARNING      late row"),
    ("[ERROR] [1733800000.123456789] [gsc]: no engine", "ERROR        no engine"),
    ("[INFO] [1733800000.123456789] [gsc]: failed 0 of 10", None),
    ("terminate called after throwing an instance of 'std::runtime_error'", "ERROR        terminate called after throwing an instance of 'std::runtime_error'"),
    ("  what():  no such file", "ERROR          what():  no such file"),
    ("run saved: /x/0007_auto (10 records, dropped 3)", "log          saved 0007_auto (3 records dropped)"),
    (ev("node_params", '{"error": "FAIL"}'), None), (ev("frame_decision", '{"reason": "failed"}'), None),
    ("GST_ARGUS: Running with following settings:", None), ("", None),
])
def test_a_line(line, want):
    assert console([line]) == ([want] if want else [])


def test_every_kill_and_error_kind_of_the_sequencer_is_shown():
    # whatever the detail: no error or kill event is ever silent
    for kind in ("KILL", "ERROR", "FAIL", "camera_failed"):
        assert len(console([ev(kind, "x")])) == 1


def test_a_repeated_warning_is_one_line_and_an_error_is_not_lost():
    t = [0.0]
    out = []
    c = qc.QuietConsole(out.append, lambda: t[0])
    for i in range(200):                         # 100 Hz for 2 s: one line, whatever its numbers
        t[0] = i * 0.01
        c.line(ev("warn", f"the estimator's state is {i * 0.01:.2f} s old"))
    assert len(out) == 1
    t[0] = 20.0
    c.line(ev("warn", "the estimator's state is 9.00 s old"))
    c.line(ev("KILL", "tilt 85 deg > 75.0"))
    c.line(ev("KILL", "tilt 86 deg > 75.0"))
    assert len(out) == 4


def test_the_preflight_lines_after_a_first_verdict():
    out = console([ev("phase", "WAIT_ARM  (ready: the pilot arms on the transmitter)"), ev("phase", "PREFLIGHT"),
                   ev("check", "FAIL attitude level: roll 5.2 pitch 0.2 deg"),
                   ev("phase", "WAIT_ARM  (ready: the pilot arms on the transmitter)"),
                   ev("phase", "ARMED_IDLE  (armed by the pilot; the override switch engages (flip it off, then on))")])
    assert out == ["preflight    PASS, arm now", "preflight    checking again: do not arm",
                   "preflight    NOT READY: attitude level: roll 5.2 pitch 0.2 deg", "preflight    PASS, arm now",
                   "armed        done: override off, then on to engage"]


def test_a_landing_is_only_called_landed_after_a_touchdown():
    assert console([ev("phase", "SETTLE  (touchdown)"), ev("phase", "WAIT_DISARM  (throttle down)")]) == ["landed       done: disarm now"]
    assert console([ev("phase", "WAIT_DISARM  (tilt 85 deg > 75.0)")]) == ["stopped      disarm now"]


def test_output_comes_in_chunks():
    out = []
    c = qc.QuietConsole(out.append)
    whole = (ev("lap", "1: 12.41 s") + "\r\n" + ev("lap", "2: 12.35 s") + "\r\n").encode()
    for i in range(len(whole)):
        c.feed("logger", whole[i:i + 1])
        c.feed("other", b"x")                    # another process's half a line does not mix in
    assert out == ["lap 1        12.41 s", "lap 2        12.35 s"]
    c.feed("logger", b"\xff\xfe\n")              # never raises
    c.feed("logger", None)


def test_the_summary_names_the_target_lap_the_drone_the_camera_and_the_detector(tmp_path):
    # a square path past the gate at (0, 0): three crossings, two laps of 8 s; the start to the first gate is not one
    table = tmp_path / "t.csv"
    rows = []
    for i in range(0, 1901):
        s = (i * 0.01 - 1.0) % 8.0               # 40 m a lap, 5 m/s
        n, e = ((5 * s, 0) if s < 2 else (10, 5 * (s - 2)) if s < 4 else (10 - 5 * (s - 4), 10) if s < 6 else (0, 10 - 5 * (s - 6)))
        rows.append(f"{i * 0.01:.2f},{i * 0.05},{n - 1e-6},{e},-1.4")
    table.write_text("# made here\nt,s,pn,pe,pd\n" + "\n".join(rows) + "\n")
    b = dict(drone="gimli", seq=dict(dry_run=False), camera_tilt=dict(planned_deg=25.0), launch_args=dict(detector_mode="ml_gsc"), vision={},
             guidance=dict(course=dict(gates=[dict(opening_centre_ned=[0, 0, -1.4], through_axis_ned=[1, 0, 0])], se3=dict(table=str(table)))))
    assert qc.summary(b) == ["target lap   8.00 s / 8.00 s", "drone        gimli, PROPS ON", "camera       25 deg", "detector     ML + GSC"]
    b["seq"]["dry_run"] = True
    b["guidance"] = {}                           # a hover
    b["launch_args"]["detector_mode"] = ("ml", "command line")
    assert qc.summary(b) == ["target lap   n/a", "drone        gimli, dry run (props off)", "camera       25 deg", "detector     ML (no GSC)"]
    assert qc.summary({})[0] == "target lap   n/a"


def test_the_target_lap_of_the_venue_race_table():
    name = "pq1_walked_frodo_0212"
    d = os.path.join(REPO, "courses", name)
    b = dict(guidance=dict(course=dict(gates=[dict(opening_centre_ned=[7.3161, 0.1522, -1.394], through_axis_ned=[0.99995, 0.01, 0.0])],
                                       se3=dict(table=os.path.join(d, f"traj_{name}_yaw_tilt25_race15.csv")))))
    assert [round(x, 2) for x in qc.target_laps(b)] == [15.2, 15.26]


def test_the_console_filter_keeps_launchs_errors_only():
    def rec(level):
        return logging.LogRecord("launch", level, "", 0, "x", None, None)
    f = qc._ErrorsOnly()
    assert [bool(f.filter(rec(x))) for x in (logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL)] == [False, False, True, True]


def test_the_flag_is_in_every_table():
    sys.path.insert(0, os.path.join(REPO, "onboard"))
    from seqlib import launch_keys, run_file
    assert run_file.LAUNCH_DEFAULTS["verbose"] == "false" and launch_keys.LAUNCH_KEYS["verbose"] == "bool"
    with open(os.path.join(REPO, "ros2_ws", "src", "aigp_nodes", "launch", "drone.launch.py"), encoding="utf-8") as f:
        assert 'DeclareLaunchArgument("verbose", default_value="false"' in f.read()
    with open(os.path.join(REPO, "tools", "preflight_day_one.py"), encoding="utf-8") as f:
        assert "drone.launch.py verbose:=true" in f.read()       # it reads launch's `process started` lines


@pytest.mark.parametrize("verbose, log_level, quiet", [("false", "warn", True), ("true", "warn", False), ("false", "info", False),
                                                       ("false", "error", True)])
def test_the_launch_is_quiet_unless_asked(monkeypatch, capsys, verbose, log_level, quiet):
    pytest.importorskip("launch")
    pytest.importorskip("ament_index_python")
    import aigp_launch_common as common
    monkeypatch.setattr(common, "_QUIET", False)
    monkeypatch.setattr(common, "_arg", lambda context, k: dict(verbose=verbose, log_level=log_level)[k])
    try:
        assert len(common.console_actions(None)) == (1 if quiet else 0) and common._QUIET is quiet
        common.say("progress")
        common.alert("three\nline\nbanner", "one line")
        assert capsys.readouterr().out == ("WARNING      one line\n" if quiet else "progress\nthree\nline\nbanner\n")
    finally:
        import launch.logging
        launch.logging.launch_config.get_screen_handler().removeFilter(qc._filter)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
