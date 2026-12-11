#!/usr/bin/env python3
"""gate_detector_node and estimator_node, each alone on hand-made messages: what a frame of rows carries and what one bad row costs.

    source ~/aigp_ros2/install/setup.bash
    python3 -s tools/ros2/test_vision_rows.py

    the attitude    --att-source fc: the frame carries the FC's roll and pitch at the capture time, not the newest. eskf (every se3 run):
                    it carries none, and the fusion uses its own at the capture time
    a bad row       a partial row with NaNs (of rank 3: the fusion threw on it) is dropped: the other row of its frame is fused and the node stays up

Linux only (the workspace sourced).
"""
import math
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def main():
    try:
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import Image
        import aigp_msgs.msg as m
        from ament_index_python.packages import get_package_prefix, get_package_share_directory
    except ImportError as e:
        print(f"SKIP: {e} (source the built workspace)")
        return 0
    tmp = tempfile.mkdtemp(prefix="aigp_vision_rows_")
    os.chdir(os.path.join(get_package_share_directory("aigp_nodes"), "config", "fastdds_local"))     # where the launch starts every process of a localhost-only run
    rclpy.init()
    n = rclpy.create_node("vision_rows_test")
    be, rel = (QoSProfile(depth=50, reliability=r) for r in (ReliabilityPolicy.BEST_EFFORT, ReliabilityPolicy.RELIABLE))
    fails, frames, verdicts = [], [], []

    def check(label, cond, extra=""):
        print(f"{'PASS' if cond else 'FAIL'} {label} {extra}")
        if not cond:
            fails.append(label)

    def stamp(msg, t):
        msg.header.stamp.sec, msg.header.stamp.nanosec = int(t), int((t - int(t)) * 1e9)
        return msg

    def start(exe, name, *args):
        bundle = os.path.join(tmp, name + ".json")
        subprocess.run([sys.executable, "-s", os.path.join(HERE, "bundle.py"), "--out", bundle, "--set", "v3_cuda=false", *args],
                       check=True, cwd=REPO, stdout=subprocess.DEVNULL)
        return subprocess.Popen([os.path.join(get_package_prefix("aigp_nodes"), "lib", "aigp_nodes", exe), "--aigp-bundle", bundle,
                                 "--ros-args", "-p", f"bundle:={bundle}"], stdout=open(os.path.join(tmp, name + ".txt"), "w"), stderr=subprocess.STDOUT)

    def stop(proc):
        alive = proc.poll() is None
        proc.terminate()
        proc.wait(timeout=10)
        return alive

    def spin(until, seconds, each):
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end and not until():
            each()
            rclpy.spin_once(n, timeout_sec=0.01)

    n.create_subscription(m.MapGateResult, "/est/mapgate", verdicts.append, rel)
    fc, est, imu = (n.create_publisher(T, topic, q) for T, topic, q in (
        (m.FcAttitude, "/fc/attitude", be), (m.EstimatorState, "/est/state", rel), (m.ImuSample, "/fc/imu", be)))
    image, order, rows = (n.create_publisher(T, topic, q) for T, topic, q in (
        (Image, "/camera/image", be), (m.EstimatorCommand, "/seq/est_cmd", rel), (m.SightingArray, "/vision/sightings", rel)))
    sub = n.create_subscription(m.SightingArray, "/vision/sightings", frames.append, rel)

    # ---- the detector: the roll turns at 20 deg/s, the picture is 0.1 s old
    t0 = time.monotonic()
    picture = Image(height=540, width=960, encoding="bgr8", step=960 * 3, data=bytes(960 * 540 * 3))
    last = [0.0]

    def turning():
        t = time.monotonic()
        a = stamp(m.FcAttitude(), t)
        a.roll_deg, a.pitch_deg = 20.0 * (t - t0), 5.0
        fc.publish(a)
        e = stamp(m.EstimatorState(), t)
        e.rpy = [math.radians(20.0 * (t - t0)), math.radians(-5.0), 0.0]
        est.publish(e)
        if t - last[0] > 0.2:
            last[0] = t
            image.publish(stamp(picture, t - 0.1))
    # no planned file flies V1pV2 (2026-12-10): the day-one file in that mode
    v1pv2 = os.path.join(tmp, "v1pv2_gsc.yaml")
    with open(os.path.join(REPO, "runs", "planned", "ml_gsc_course_tilt00_lap60.yaml"), encoding="utf-8") as src, open(v1pv2, "w", encoding="utf-8") as f:
        f.write(src.read().replace("detector_mode: ml_gsc", "detector_mode: v1pv2_gsc").replace("gate_detector: learned", "gate_detector: V1pV2"))
    for source, args in (("fc", ["--", "--drone", "gollum", "--profile", "course_0185", "--runs-dir", tmp]),
                         ("eskf", ["--run", v1pv2])):
        proc = start("gate_detector_node", source, *args)
        frames.clear()
        spin(lambda: len(frames) >= 8, 30.0, turning)
        check(f"att-source {source}: frames come", len(frames) >= 8 and stop(proc), str(len(frames)))
        got = frames[3:]                               # the first ones may be from before the attitude's first replies
        if source == "eskf":
            check("att-source eskf: no attitude in the frame", got and not any(f.has_level_rp for f in got))
        else:
            off = [math.degrees(f.level_rp[0]) - 20.0 * (f.header.stamp.sec + f.header.stamp.nanosec * 1e-9 - t0) for f in got]
            check("att-source fc: the roll at the capture time", got and all(f.has_level_rp for f in got) and max(map(abs, off)) < 0.2,
                  "off by " + " ".join(f"{x:+.2f}" for x in off) + " deg")
    n.destroy_subscription(sub)

    # ---- the estimator: in flight, a frame of a partial row with a NaN and a whole gate
    proc = start("estimator_node", "estimator", "--run", "runs/planned/ml_gsc_course_tilt00_lap60.yaml")

    def still():
        s = stamp(m.ImuSample(), time.monotonic())
        s.acc_counts = [0, 0, 512]
        imu.publish(s)
    spin(lambda: rows.get_subscription_count() > 0 and order.get_subscription_count() > 0, 20.0, still)
    spin(lambda: False, 1.5, still)
    for kind in (m.EstimatorCommand.START_MAP, m.EstimatorCommand.PITCH_FROM_FILE, m.EstimatorCommand.SET_ARMED):
        order.publish(m.EstimatorCommand(kind=kind, now=time.monotonic()))
    spin(lambda: False, 0.5, still)
    for bad in (False, True):                          # the good frame first: it is fused, so the second one's row would be
        t = time.monotonic() - 0.03
        whole = m.Sighting(t_cap=t, pos_body=[7.0, 0.0, 0.0], has_normal=True, normal_body=[-1.0, 0.0, 0.0], range_trusted=True,
                           range_sigma_m=math.nan, reproj_px=0.5, area_px=5000.0, method="net", normal_sigma=math.nan)
        part = m.Sighting(t_cap=t, det=1, pos_body=[7.0, 0.0, 0.0], method="gsc", part_k=3, part_u=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                          part_r=[math.nan] * 9 if bad else [0.04, 0.0, 0.0, 0.0, 0.04, 0.0, 0.0, 0.0, 0.04], range_sigma_m=math.nan, normal_sigma=math.nan)
        verdicts.clear()
        rows.publish(stamp(m.SightingArray(sightings=[part, whole]), t))
        spin(lambda: any(v.method == "net" for v in verdicts), 5.0, still)
        check(f"a partial row {'with NaNs: dropped, the whole gate' if bad else 'and a whole gate: both'} judged",
              sorted(v.method for v in verdicts) == (["net"] if bad else ["gsc", "net"]), str([(v.method, v.status) for v in verdicts]))
    check("the estimator is still up", stop(proc))

    n.destroy_node()
    rclpy.shutdown()
    if fails:
        for f in sorted(os.listdir(tmp)):
            if f.endswith(".txt"):
                with open(os.path.join(tmp, f), encoding="utf-8", errors="replace") as h:
                    print(f"---- {f}\n{h.read()[-1500:]}")
        print(f"FAILED: {fails}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
