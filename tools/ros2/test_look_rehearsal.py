#!/usr/bin/env python3
"""The laptop rehearsal of the LOOK, end to end (2026-11-23): a live look with no FC and GStreamer's test source, then look_eval in V3.

    python3 -s tools/ros2/test_look_rehearsal.py [--ws-setup ros2_ws/install/setup.bash] [--ros-setup /opt/ros/humble/setup.bash]
                                                [--look-s 15] [--ros-domain 117] [--keep]

  1. `ros2 launch aigp_nodes look.launch.py fc:=none test_source:=true detector_mode:=v3 look_s:=15` with a run file of look_eval's
     form (drone gollum, profile course, runs into a temporary folder, its own ROS domain): the recording path of the live look
     (image_source_node record_video:=true -> camera.mkv; the logger -> flight.aigplog; look_node -> look_rows.jsonl) without the drone;
  2. camera.mkv's frames: its packets (the container's frame count) == camera_video.json's `frames` == the frames that decode;
  3. `tools/look_eval.py run LOOK --drone gollum --modes v3 --no-sheet`: the clip (no est records: an all-NaN pose, said so), V3's
     mode_probe on it, the look replayed through V3's graph (camera.mkv alone: the recording has no FC records). It must exit 0 and
     its v3 row must carry numbers: the primary latency and kept-up share (mode_probe) and the replay's detector frames and share of
     frames processed; the notes must say the look had no FC and no estimator records.

SKIPS (exit 0, the reason printed) where it cannot run: not Linux, no ROS 2 setup script, no built workspace (look_node, mode_probe),
no ffmpeg / ffprobe, or a GStreamer element the recording path needs is missing. About 1.5 min (15 s look, the probe, a real-time
replay). Registered in scenarios/unit_tests.yaml. No environment variable is read or set: the setup scripts are given as flags and
sourced in the child shell (ROS's own install-path plumbing), the settings are launch arguments and the run file.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tools"))

# the GStreamer elements of the live look's recording path on a laptop: native/camera/gst_camera.cpp TEST_PIPELINE_H264 and
# native/recording/video_recorder.cpp (appsrc ! h264parse ! matroskamux ! filesink)
GST_ELEMENTS = ("videotestsrc", "x264enc", "h264parse", "appsink", "appsrc", "matroskamux", "filesink", "identity", "tee", "queue")


def skip(why):
    print(f"SKIP: {why}", flush=True)
    return 0


def why_not(a):
    """None when the rehearsal can run here, else why not"""
    if not sys.platform.startswith("linux"):
        return "Linux only (ROS 2 Humble, GStreamer)"
    if not os.path.isfile(a.ros_setup):
        return f"no ROS 2 setup script at {a.ros_setup} (--ros-setup)"
    if not os.path.isfile(a.ws_setup):
        return f"no built workspace at {a.ws_setup} (ros2_ws/build.sh; --ws-setup)"
    lib = os.path.join(os.path.dirname(a.ws_setup), "aigp_nodes", "lib", "aigp_nodes")
    for exe in ("look_node", "mode_probe", "image_source_node", "vision_node"):
        if not os.access(os.path.join(lib, exe), os.X_OK):
            return f"the workspace has no {exe} ({lib}): build it (ros2_ws/build.sh)"
    for tool in ("ffmpeg", "ffprobe", "gst-inspect-1.0"):
        if not shutil.which(tool):
            return f"no {tool} on this machine"
    missing = [e for e in GST_ELEMENTS if subprocess.run(["gst-inspect-1.0", "--exists", e]).returncode != 0]
    if missing:
        return f"GStreamer plugins missing: {', '.join(missing)} (gstreamer1.0-plugins-base / -good / -bad / -ugly)"
    return None


def ffcount(mkv, what):
    """packets (what=packets: the container's frames, no decode) or decoded frames (what=frames) of camera.mkv's video stream"""
    key = "nb_read_packets" if what == "packets" else "nb_read_frames"
    out = subprocess.run(["ffprobe", "-v", "error", "-count_" + what, "-select_streams", "v:0", "-show_entries", f"stream={key}",
                          "-of", "csv=p=0", mkv], capture_output=True, text=True, check=True).stdout.strip()
    return int(out)


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ros-setup", default="/opt/ros/humble/setup.bash")
    ap.add_argument("--ws-setup", default=os.path.join(REPO, "ros2_ws", "install", "setup.bash"))
    ap.add_argument("--look-s", type=float, default=15.0)
    ap.add_argument("--ros-domain", type=int, default=117, help="the look's and the replay's ROS domain: apart from other graphs here")
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder (printed)")
    a = ap.parse_args(argv)
    a.ws_setup = os.path.abspath(os.path.expanduser(a.ws_setup))
    why = why_not(a)
    if why:
        return skip(why)
    import look_eval as L
    tmp = tempfile.mkdtemp(prefix="aigp_look_rehearsal_")
    ok = False
    try:
        runs = os.path.join(tmp, "runs")
        rf = os.path.join(tmp, "look.yaml")
        with open(rf, "w", encoding="utf-8", newline="\n") as f:
            f.write(L.run_file_text("gollum", "course", runs, ros_domain=a.ros_domain))
        # 1. the live look: no FC, the test source, V3
        launch = (f"ros2 launch aigp_nodes look.launch.py run:='{rf}' detector_mode:=v3 fc:=none test_source:=true "
                  f"look_s:={a.look_s:g} probe:=false")
        log = os.path.join(tmp, "look.log")
        t0 = time.monotonic()
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.run(["bash", "-c", f"source {a.ros_setup} && source {a.ws_setup} && cd '{REPO}' && {launch}"],
                                stdout=f, stderr=subprocess.STDOUT, timeout=a.look_s + 120).returncode
        looks = sorted(glob.glob(os.path.join(runs, "*_look")))
        print(f"look: launch exit {rc} after {time.monotonic() - t0:.0f} s, {looks[-1] if looks else 'NO run'} ({log})", flush=True)
        assert rc == 0, f"the look's launch exited {rc}: {log}"
        assert looks, f"the look recorded no NNNN_look run under {runs}: {log}"
        look = looks[-1]
        for name in ("camera.mkv", "camera_video.json", "flight.aigplog", "look_rows.jsonl", "meta.json"):
            assert os.path.isfile(os.path.join(look, name)), f"{look} has no {name}"
        meta = json.load(open(os.path.join(look, "meta.json"), encoding="utf-8")).get("look") or {}
        assert meta.get("fc") == "none" and meta.get("seeded") is False, meta
        # 2. camera.mkv: the container's frames, camera_video.json's, the decodable ones
        cv = json.load(open(os.path.join(look, "camera_video.json"), encoding="utf-8"))
        mkv = os.path.join(look, "camera.mkv")
        packets, decoded = ffcount(mkv, "packets"), ffcount(mkv, "frames")
        print(f"camera.mkv: {packets} packets, camera_video.json {cv.get('frames')} frames ({cv.get('errors')} errors), {decoded} decode; "
              f"look_node: {meta.get('camera_frames')} camera frames, {meta.get('detector_frames')} detector frames", flush=True)
        assert packets == cv["frames"] == decoded, (packets, cv["frames"], decoded)
        assert cv.get("errors") == 0, cv
        assert decoded >= 0.5 * 30.0 * a.look_s, f"only {decoded} frames in a {a.look_s:g} s look at 30 fps"
        # 3. look_eval in V3
        out = os.path.join(tmp, "eval")
        elog = os.path.join(tmp, "look_eval.log")
        t1 = time.monotonic()
        with open(elog, "w", encoding="utf-8") as f:
            rc = subprocess.run([sys.executable, "-s", os.path.join(REPO, "tools", "look_eval.py"), "run", look, "--drone", "gollum",
                                 "--modes", "v3", "--label", "laptop rehearsal", "--no-sheet", "--out", out, "--ros-setup", a.ros_setup,
                                 "--ws-setup", a.ws_setup, "--ros-domain", str(a.ros_domain)],
                                stdout=f, stderr=subprocess.STDOUT, timeout=600).returncode
        print(f"look_eval: exit {rc} after {time.monotonic() - t1:.0f} s ({elog})", flush=True)
        assert rc == 0, f"look_eval exited {rc}: {elog}"
        rep = json.load(open(os.path.join(out, "look_eval.json"), encoding="utf-8"))
        print(rep["text"], flush=True)
        rows = [r for r in rep["rows"] if r["mode"] == "v3"]
        assert len(rows) == 1, rep["modes"]
        r = rows[0]
        assert all(num(x) for x in r["primary_latency_ms"]) and num(r["kept_up_frac"]), f"v3 has no mode_probe numbers: {r['verdict']}"
        s = r.get("seen") or {}
        assert num(s.get("detector_frames")) and s["detector_frames"] > 0 and num(s.get("processed_frac")), f"v3's replay saw nothing: {r}"
        assert rep["recording"] == {"fc": False, "est": False} and len(rep["notes"]) == 2, rep.get("notes")
        ok = True
        print(f"PASS: v3 primary latency p50/p99 {r['primary_latency_ms']} ms, kept up {r['kept_up_frac']}, replay {s['detector_frames']} "
              f"detector frames of {s.get('camera_frames')} camera frames (processed {s['processed_frac']})", flush=True)
        return 0
    finally:
        if a.keep or not ok:
            print(f"(kept {tmp})", flush=True)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
