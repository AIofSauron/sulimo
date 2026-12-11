#!/usr/bin/env python3
"""The world Gazebo renders against what the stack believes: every gate where the survey map puts it, the venue
mesh's opening the measured gate's, the camera's tilt, lever arm and intrinsics the drone's calibration.

    python3 -s tools/ros2/world_check.py BUNDLE.json [--look venue]

The world is gazebo_world.make's own text for the bundle; the references are read from their sources, not from the
bundle: flight_client/course_map_pq1.json, calibration/<drone>/camera_intrinsics.json, the gate frame's tape
(2.69875 m outside, 1.4986 m opening). Bars: gates 1 mm and 0.01 deg, the opening 1 mm, the camera exact (1e-6).
"""
import argparse
import base64
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(REPO, "tools", "ros2")]
import gazebo_world  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("bundle")
ap.add_argument("--look", default="venue")
a = ap.parse_args()
b = json.load(open(a.bundle))
world = ET.fromstring(gazebo_world.make(b, look=a.look)).find("world")
fails = []


def check(what, err, bar, unit):
    ok = err <= bar
    print(f"{'PASS' if ok else 'FAIL'}  {what}: {err:.3g} {unit} (bar {bar:g})")
    if not ok:
        fails.append(what)


def pose(el):
    return [float(x) for x in el.find("pose").text.split()]


# the gates: the map's opening centres and through-axes, turned into Gazebo's x north, y west, z up
gates = json.load(open(os.path.join(REPO, "flight_client", "course_map_pq1.json")))["gates"]
models = {m.get("name"): m for m in world.findall("model")}
pos_err, yaw_err = 0.0, 0.0
seen = set()
for g in gates:
    c, ax = g["opening_centre_ned"], g["through_axis_ned"]
    key = tuple(np.round(c, 4))
    if key in seen:          # the map repeats each physical gate per lap; the world draws it once
        continue
    seen.add(key)
    m = [p for p in (pose(models[n]) for n in models if n.startswith("gate_"))
         if np.allclose(p[:3], [c[0], -c[1], -c[2]], atol=0.05)]
    if len(m) != 1:
        fails.append(f"gate {g['lap_gate']}: {len(m)} world models at the map's opening")
        print(f"FAIL  gate {g['lap_gate']}: {len(m)} world models at the map's opening")
        continue
    p = m[0]
    pos_err = max(pos_err, float(np.linalg.norm(np.array(p[:3]) - [c[0], -c[1], -c[2]])))
    want = -math.atan2(ax[1], ax[0])
    yaw_err = max(yaw_err, abs(math.degrees(math.atan2(math.sin(p[5] - want), math.cos(p[5] - want)))))
check(f"{len(seen)} gates' positions, worst", pos_err, 1e-3, "m")
check(f"{len(seen)} gates' headings, worst", yaw_err, 0.01, "deg")
n_world = sum(1 for n in models if n.startswith("gate_"))
if n_world != len(seen):
    fails.append(f"the world has {n_world} gates, the map {len(seen)}")
    print(f"FAIL  the world has {n_world} gate models, the map {len(seen)} openings")

# the venue mesh: the opening's half size is the least max(|y|, |z|) of the panel's face vertices
if a.look == "venue":
    gl = json.load(open(os.path.join(gazebo_world.VENUE_DIR, "gate.gltf")))
    blob = base64.b64decode(gl["buffers"][0]["uri"].split(",", 1)[1])
    face = gl["materials"].index(next(m for m in gl["materials"] if m["name"] == "face"))
    prim = next(p for p in gl["meshes"][0]["primitives"] if p["material"] == face)
    acc = gl["accessors"][prim["attributes"]["POSITION"]]
    view = gl["bufferViews"][acc["bufferView"]]
    P = np.frombuffer(blob, np.float32, acc["count"] * 3, view["byteOffset"]).reshape(-1, 3)
    half_in = float(np.min(np.maximum(np.abs(P[:, 1]), np.abs(P[:, 2]))))
    half_out = float(np.max(np.abs(P[:, 1])))
    check("the mesh's opening against the tape's 1.4986 m", abs(2 * half_in - 1.4986), 1e-3, "m")
    check("the mesh's frame against the tape's 2.69875 m", abs(2 * half_out - 2.69875), 1e-3, "m")

# the camera: the drone model's sensor against the drone's calibration file
cal = json.load(open(os.path.join(REPO, "calibration", b["drone"], "camera_intrinsics.json")))
drone = models["drone"]
s = pose(drone.find("link").find("sensor"))
over = b["params"].get("DET_CAMERA_TILT_DEG", {}).get("value")    # a sweep's mount: it wins over the file (camera_model.py)
tilt = math.radians(float(over) if over is not None else cal["camera_tilt_deg"])
print(f"the tilt in force: {math.degrees(tilt):+.2f} deg ({'DET_CAMERA_TILT_DEG' if over is not None else 'the calibration file'})")
lever = cal["camera_offset_body_m"]
check("the sensor's pitch against the tilt in force (Gazebo: -tilt)", abs(s[4] + tilt), 1e-6, "rad")
check("the sensor's lever arm against the calibration's (Gazebo: x, -y, -z)",
      float(np.linalg.norm(np.array(s[:3]) - [lever[0], -lever[1], -lever[2]])), 1e-4, "m")
check("the estimator's tilt against the tilt in force", abs(b["est"]["host"]["camera_tilt_rad"] - tilt), 1e-9, "rad")
check("the detector's tilt against the tilt in force", abs(b["vision"]["detector"]["camera_tilt_rad"] - tilt), 1e-9, "rad")
check("the estimator's lever arm against the calibration's", float(np.linalg.norm(np.array(b["est"]["cam_offset"]) - lever)), 1e-9, "m")
K = np.array(cal["camera_matrix"]); Kd = np.array(b["vision"]["detector"]["detect"]["K"])
scale = b["vision"]["tap_width"] / cal["image_width"]
check("the detector's K against the calibration's at the tap", float(np.abs(Kd[:2] - K[:2] * scale).max()), 1e-6, "px")
check("the detector's distortion against the calibration's",
      float(np.abs(np.array(b["vision"]["detector"]["detect"]["dist"]) - np.ravel(cal["distortion_coefficients"])).max()), 1e-12, "")
cam = drone.find("link").find("sensor").find("camera")
W = int(cam.find("image").find("width").text)
hfov = float(cam.find("horizontal_fov").text)
w_r, h_r, hfov_r, _lens, _c = gazebo_world.render_camera(b)
check("the rendered pinhole's field against sim_camera's", abs(hfov - hfov_r), 1e-6, "rad")
print(f"the render: {W} px wide, {math.degrees(hfov):.2f} deg (the relay distorts it to the calibrated {cal['image_width']} px)")
print("world_check:", "PASS" if not fails else f"FAIL ({len(fails)}): " + "; ".join(fails))
sys.exit(1 if fails else 0)
