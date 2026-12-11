#!/usr/bin/env python3
"""The course as a Gazebo Harmonic world (stage R3 of docs/architecture/cpp-port-and-ros2.md):
the map's gates as red frames where the map says they stand, and the drone as a camera that is
put where the simulator node says the drone is.

    python3 -s tools/ros2/gazebo_world.py --bundle bundle.json --out course.sdf

Everything comes from the configuration bundle (tools/ros2/bundle.py), so the world shows the
detector what the estimator's map expects:

    gates     the bundle's `est.gates` (flight_client/course_map_pq1.json's openings): the centre
              of each opening and its through-axis, NED. A frame is the real gate's (the
              bundle's `sim.gate`: 2.699 m outside, a 1.499 m opening, 0.10 m deep), red.
    camera    the mount's tilt and lever arm (`est.host.camera_tilt_rad`, `est.cam_offset`), at
              the camera's frame rate, and one of two lenses:
                - a calibrated camera (the bundle's detector has a distortion: DET_CALIB 1, as
                  runs/gazebo.yaml flies since 2026-10-09): an UNDISTORTED pinhole with the
                  real camera's field and 10 % more (tools/ros2/sim_camera.py render_pinhole:
                  Gollum 2230 x 1272 at f 1267.5), which the relay (image_source_node,
                  `distort_map`) turns into the real camera's distorted 1920 x 1080 picture with
                  OpenCV's exact model. `--distort-map FILE` writes that map. Gazebo's own
                  `<distortion>` is not used: its conventions are not verified against OpenCV's.
                - the ideal pinhole (DET_CALIB 0): the detector's intrinsics at the tap width,
                  rendered as they are.
    frames    Gazebo's world is x north, y WEST, z up: NED turned half a turn about north. The
              drone's link is x forward, y left, z up: FRD turned the same way. gz_pose.py
              applies the same turn to the simulator's pose.

Gazebo only renders: no physics moves the drone (the plant is sim_node's; the model is
kinematic and weightless) and nothing here reads Gazebo's clock.
"""
import argparse
import json
import math
import os
import sys

WORLD = "aigp_course"


def _gate(i, p, axis, size):
    """One gate: four red members round the opening, the frame's normal along `axis`. `size` is
    the bundle's sim.gate (outer, inner, depth, m), the frame the simulator's plant strikes."""
    OUTER, INNER, DEPTH = float(size["outer"]), float(size["inner"]), float(size["depth"])
    n, e, d = (float(x) for x in p)
    yaw = -math.atan2(float(axis[1]), float(axis[0]))            # y is west: the heading's sign flips
    w = (OUTER - INNER) / 2.0                                    # a member's width
    off = INNER / 2.0 + w / 2.0
    members = [("top", (0, 0, off), (DEPTH, OUTER, w)), ("bottom", (0, 0, -off), (DEPTH, OUTER, w)),
               ("left", (0, off, 0), (DEPTH, w, INNER)), ("right", (0, -off, 0), (DEPTH, w, INNER))]
    out = [f'    <model name="gate_{i}">', "      <static>true</static>",
           f"      <pose>{n:.4f} {-e:.4f} {-d:.4f} 0 0 {yaw:.6f}</pose>", '      <link name="frame">']
    for name, (x, y, z), (sx, sy, sz) in members:
        out += [f'        <visual name="{name}">', f"          <pose>{x} {y:.4f} {z:.4f} 0 0 0</pose>",
                f"          <geometry><box><size>{sx} {sy:.4f} {sz:.4f}</size></box></geometry>",
                "          <material><ambient>1 0 0 1</ambient><diffuse>1 0 0 1</diffuse><specular>0 0 0 1</specular>"
                "<emissive>0.85 0 0 1</emissive></material>", "        </visual>"]
    out += ["      </link>", "    </model>"]
    return out


VENUE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venue")
BACKDROP_R = 45.0          # m: the panorama's sphere, round the course's middle (the course spans ~50 x 25 m)
LOOKS = ("venue", "plain")
LIGHT_GAIN = 2.11          # the venue look's directional lights, measured against 0185 (_scene, THE LIGHT)
RENDER_RESPONSE = 0.488    # ogre2's rendered linear value per (albedo x nominal irradiance), measured likewise


def gate_mesh_name(p, mesh=None):
    """gate.gltf (the frame on its two 1.75 in feet) or gate_top.gltf (the frame alone: gate 9's top frame, stacked
    on the bottom one). `mesh` ("stand" / "top", a gate dict's optional key, default None: the map's own rule) chooses
    explicitly, which the training set's random layouts need for a hung frame below 3 m; the rule without it is an
    opening more than 3 m up."""
    if mesh is None:
        return "gate_top.gltf" if -float(p[2]) > 3.0 else "gate.gltf"
    if mesh not in ("stand", "top"):
        raise SystemExit(f"gazebo_world: gate mesh {mesh!r}, not 'stand' or 'top'")
    return "gate_top.gltf" if mesh == "top" else "gate.gltf"


def _venue_gate(i, p, axis, venue, mesh_key=None):
    """One gate as the measured PBR mesh (venue_assets.py): gate.gltf on its stand, or gate_top.gltf
    for an opening more than 3 m up (gate 9's top frame, stacked on the bottom one)."""
    n, e, d = (float(x) for x in p)
    yaw = -math.atan2(float(axis[1]), float(axis[0]))
    mesh = gate_mesh_name(p, mesh_key)
    return [f'    <model name="gate_{i}">', "      <static>true</static>",
            f"      <pose>{n:.4f} {-e:.4f} {-d:.4f} 0 0 {yaw:.6f}</pose>", '      <link name="frame">',
            f'        <visual name="panel"><geometry><mesh><uri>file://{os.path.join(venue, mesh)}</uri></mesh></geometry>'
            "<cast_shadows>true</cast_shadows></visual>", "      </link>", "    </model>"]


def _srgb_to_linear(c8):
    c = c8 / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _scene(look, bundle, venue):
    """The scene, its lights, the floor and (venue) the backdrop."""
    if look == "plain":
        return ["    <scene><ambient>0.8 0.8 0.8 1</ambient><background>0.55 0.6 0.65 1</background><grid>false</grid><shadows>false</shadows></scene>",
                '    <light type="directional" name="sun"><pose>0 0 20 0 0 0</pose><diffuse>0.7 0.7 0.7 1</diffuse>'
                "<specular>0.1 0.1 0.1 1</specular><direction>-0.3 0.2 -0.9</direction><cast_shadows>false</cast_shadows></light>",
                '    <model name="floor"><static>true</static><link name="l"><visual name="v"><geometry><plane><normal>0 0 1</normal>'
                "<size>200 200</size></plane></geometry><material><ambient>0.45 0.45 0.42 1</ambient><diffuse>0.45 0.45 0.42 1</diffuse>"
                "</material></visual></link></model>"]
    pano = json.load(open(os.path.join(venue, "venue_panorama.json"), encoding="utf-8"))
    ps = [g["p"] for g in bundle["est"]["gates"]]
    cn = (min(q[0] for q in ps) + max(q[0] for q in ps)) / 2.0
    ce = (min(q[1] for q in ps) + max(q[1] for q in ps)) / 2.0
    R = BACKDROP_R
    # THE LIGHT. The colours of tools/ros2/venue/ are what the camera SAW under the venue's light
    # (gate_albedo.json, venue_panorama.json), so they are used as albedos under a light chosen to
    # give back what was seen. Its shape: ambient 0.3; the ceiling, one directional light from
    # straight above tipped 10 deg, casting the shadows; four fills from the four quarters 45 deg
    # up, no shadows (the hall's many lamps and its walls). Per unit of LIGHT_GAIN the ceiling is
    # 0.3 and each fill 0.75, so a vertical face receives 0.3 + LIGHT_GAIN (0.75 cos 45 (|cos f| +
    # |sin f|) + 0.3 sin 10), within +-12 % whatever its heading f (0.727 LIGHT_GAIN on average),
    # and the floor 0.3 + LIGHT_GAIN (4 x 0.75 sin 45 + 0.3 cos 10).
    #
    # LIGHT_GAIN is MEASURED, once, against 0185 (docs/architecture/ros2.md, "Parity"): at gain 1
    # (a nominal irradiance of 1.03 on a gate's face) the rendered panel came out at V 85 against
    # the real gate-frames' 112 (per-gate-frame medians, range <= 15 m, n 491): in linear light
    # 0.0908 = RESPONSE x 0.181 (the texture's panel) x 1.03, RESPONSE = 0.488 (ogre2's PBS:
    # Lambert's 1/pi, Fresnel and roughness against a nominal irradiance). V 112 is linear 0.162,
    # so the face needs a nominal 0.162 / (0.181 x 0.488) = 1.83: LIGHT_GAIN = (1.83 - 0.3) / 0.727
    # = 2.11. The floor's colour is its measured one divided by what it receives, RESPONSE included
    # (in linear light: ogre2 shades in linear and writes sRGB).
    gain, response = LIGHT_GAIN, RENDER_RESPONSE
    e_floor = response * (0.3 + gain * (4 * 0.75 * math.sin(math.radians(45)) + 0.3 * math.cos(math.radians(10))))
    fr, fg, fb = (_srgb_to_linear(c) / e_floor for c in pano["floor_srgb"])
    fill, ceil = 0.75, 0.3         # colours are clamped to 1 in SDF: the gain goes in <intensity>
    fills = []
    for k, az in enumerate((0, 90, 180, 270)):
        dx, dy = -math.cos(math.radians(az)) * math.cos(math.radians(45)), -math.sin(math.radians(az)) * math.cos(math.radians(45))
        fills.append(f'    <light type="directional" name="fill_{k}"><diffuse>{fill} {fill} {fill} 1</diffuse><intensity>{gain:.4f}</intensity>'
                     f"<specular>0 0 0 1</specular><direction>{dx:.4f} {dy:.4f} {-math.sin(math.radians(45)):.4f}</direction>"
                     "<cast_shadows>false</cast_shadows></light>")
    return [
        "    <scene><ambient>0.3 0.3 0.3 1</ambient><background>0 0 0 1</background><grid>false</grid><shadows>true</shadows></scene>",
        f'    <light type="directional" name="ceiling"><pose>0 0 12 0 0 0</pose><diffuse>{ceil} {ceil} {ceil} 1</diffuse><intensity>{gain:.4f}</intensity>'
        "<specular>0.05 0.05 0.05 1</specular><direction>0.1736 0.0 -0.9848</direction><cast_shadows>true</cast_shadows></light>",
        *fills,
        # the floor: the venue's black rubber (venue_panorama.json floor_srgb), as an albedo
        f'    <model name="floor"><static>true</static><link name="l"><visual name="v"><cast_shadows>false</cast_shadows>'
        f"<geometry><plane><normal>0 0 1</normal><size>{2 * R:.0f} {2 * R:.0f}</size></plane></geometry>"
        f"<material><ambient>{fr:.5f} {fg:.5f} {fb:.5f} 1</ambient><diffuse>{fr:.5f} {fg:.5f} {fb:.5f} 1</diffuse>"
        "<specular>0.01 0.01 0.01 1</specular></material></visual></link></model>",
        # the backdrop: the panorama on a sphere round the course's middle at the camera's height
        f'    <model name="backdrop"><static>true</static><pose>{cn:.3f} {-ce:.3f} 1.35 0 0 0</pose><link name="l">'
        f'<visual name="v"><cast_shadows>false</cast_shadows><geometry><mesh><uri>file://{os.path.join(venue, "backdrop.gltf")}</uri>'
        f"<scale>{R} {R} {R}</scale></mesh></geometry></visual></link></model>"]


def camera(bundle):
    """(width, height, fx, fy, cx, cy, dist or None, fps) of the detector's input."""
    v = bundle.get("vision")
    if not v:
        raise SystemExit("gazebo_world: the bundle has no `vision` section (fly with --gate-source camera)")
    K = v["detector"]["detect"]["K"]
    K = K if isinstance(K[0], (int, float)) else [x for row in K for x in row]
    fx, fy, cx, cy = float(K[0]), float(K[4]), float(K[2]), float(K[5])
    cam = v["camera"]
    width = int(v["tap_width"]) or int(cam["width"])
    height = int(round(width * float(cam["height"]) / float(cam["width"])))
    dist = [float(x) for x in (v["detector"]["detect"].get("dist") or [])]
    return width, height, fx, fy, cx, cy, (dist if len(dist) == 5 and any(dist) else None), int(cam.get("fps", 30))


def render_camera(bundle, stage=False):
    """What Gazebo renders: (width, height, hfov, the SDF <lens> text, sim_camera.Camera or None).
    With a distortion the undistorted pinhole of sim_camera.render_pinhole (square pixels, centred:
    Gazebo's default, so no <lens> is written) and the Camera the relay distorts it to; without,
    the detector's own intrinsics at the tap width. `stage`: the camera stage's wider pinhole
    (camera_stage.STAGE_MARGIN_DEG more on every side; the relay's stage:=true needs it)."""
    width, height, fx, fy, cx, cy, dist, fps = camera(bundle)
    if dist:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import sim_camera
        cam = sim_camera.Camera.from_bundle(bundle)
        if stage:
            import camera_stage
            W, H, _f, _cx, _cy, hfov = cam.render_pinhole(margin_deg=camera_stage.STAGE_MARGIN_DEG)
        else:
            W, H, _f, _cx, _cy, hfov = cam.render_pinhole()
        return W, H, hfov, "", cam
    hfov = 2.0 * math.atan(width / (2.0 * fx))
    lens = (f"<lens><intrinsics><fx>{fx:.6f}</fx><fy>{fy:.6f}</fy><cx>{cx:.6f}</cx><cy>{cy:.6f}</cy><s>0</s></intrinsics></lens>")
    return width, height, hfov, lens, None


def _signs(venue):
    """The floor signs and banners (venue_measure.py signs, venue_assets.py): flat panels where 0185's
    frames put their feet on the floor, facing where they were seen from."""
    path = os.path.join(venue, "signs.json")
    if not os.path.exists(path):
        return []
    out = []
    for i, sg in enumerate(json.load(open(path, encoding="utf-8"))["signs"]):
        mesh = os.path.join(venue, "signs", f"sign_{i:02d}.gltf")
        yaw = -math.radians(sg["facing_deg"])                   # the panel's +x towards its viewers; y is west
        out += [f'    <model name="sign_{i:02d}"><static>true</static>',
                f"      <pose>{sg['n']:.3f} {-sg['e']:.3f} 0 0 0 {yaw:.5f}</pose>",
                f'      <link name="l"><visual name="v"><geometry><mesh><uri>file://{mesh}</uri></mesh></geometry>'
                "<cast_shadows>true</cast_shadows></visual></link></model>"]
    return out


def make(bundle, look="plain", venue=VENUE_DIR, signs=True, stage=False):
    """The world's SDF text for a bundle. `look`: plain (red boxes, bright and shadowless: the
    world before 2026-10-10) or venue (the measured gate mesh, the venue's light, floor and
    backdrop: tools/ros2/venue/)."""
    if look not in LOOKS:
        raise SystemExit(f"gazebo_world: look {look!r}, not one of {LOOKS}")
    venue = os.path.abspath(venue)
    fps = camera(bundle)[7]
    width, height, hfov, lens, _cam = render_camera(bundle, stage)
    if stage and _cam is None:
        raise SystemExit("gazebo_world: --stage needs a calibrated camera (the bundle's detector has no distortion)")
    tilt = float(bundle["est"]["host"]["camera_tilt_rad"])
    ox, oy, oz = (float(x) for x in bundle["est"]["cam_offset"])
    s = ['<?xml version="1.0"?>', '<sdf version="1.9">', f'  <world name="{WORLD}">',
         '    <physics name="none" type="ignored"><max_step_size>0.01</max_step_size><real_time_factor>' + '%g' % float(bundle['sim'].get('real_time_factor', 1.0)) + '</real_time_factor></physics>',
         '    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>',
         '    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>',
         '    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>',
         '    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>',
         "    <gravity>0 0 0</gravity>"]
    s += _scene(look, bundle, venue)
    for i, g in enumerate(bundle["est"]["gates"]):
        s += (_venue_gate(i, g["p"], g["axis"], venue, g.get("mesh")) if look == "venue"
              else _gate(i, g["p"], g["axis"], bundle["sim"]["gate"]))
    if look == "venue" and signs:
        s += _signs(venue)
    s += ['    <model name="drone">', "      <pose>0 0 0.1 0 0 0</pose>",
          # the pose Gazebo renders from, every step, stamped with its sim time: /model/drone/pose
          # (tools/ros2/gz_pose_log.py; the ground-truth corners of a closed-loop flight)
          '      <plugin filename="gz-sim-pose-publisher-system" name="gz::sim::systems::PosePublisher">'
          "<publish_link_pose>false</publish_link_pose><publish_model_pose>true</publish_model_pose>"
          "<publish_nested_model_pose>true</publish_nested_model_pose><use_pose_vector_msg>false</use_pose_vector_msg>"
          "<update_frequency>-1</update_frequency></plugin>",
          '      <link name="base">',
          "        <gravity>false</gravity><kinematic>true</kinematic>",
          "        <inertial><mass>0.8</mass><inertia><ixx>0.01</ixx><iyy>0.01</iyy><izz>0.01</izz></inertia></inertial>",
          # the body: a plate under the camera, out of its view
          '        <visual name="body"><pose>0 0 -0.06 0 0 0</pose><geometry><box><size>0.25 0.25 0.02</size></box></geometry>'
          "<material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.1 0.1 0.1 1</diffuse></material></visual>",
          # the camera: x forward, tilted up by the mount's tilt (a pitch up is a negative turn about y, left)
          f'        <sensor name="camera" type="camera"><pose>{ox:.4f} {-oy:.4f} {-oz:.4f} 0 {-tilt:.6f} 0</pose>',
          f"          <update_rate>{fps}</update_rate><always_on>1</always_on><topic>/sim/camera/image_raw</topic>",
          f"          <camera><horizontal_fov>{hfov:.6f}</horizontal_fov><image><width>{width}</width><height>{height}</height>"
          f"<format>R8G8B8</format></image><clip><near>0.05</near><far>200</far></clip>{lens}</camera>",
          "        </sensor>", "      </link>", "    </model>", "  </world>", "</sdf>", ""]
    return "\n".join(s)


# ------------------------------------------------------------------------- the camera stage ---
# `--stage FILE` (gazebo.launch.py stage:=true): the world renders the camera stage's wider pinhole
# (camera_stage.STAGE_MARGIN_DEG past sim_camera's 10 %), and FILE carries what the relay's stage
# needs that the picture does not (native/sim_camera/camera_stage.hpp): the real lens, the render's
# pinhole, the mount, the shutter, the sensor model, and THE SCENE AS GEOMETRY -- every triangle
# Gazebo draws that can stand in front of the camera, in NED, so the relay ray-casts the depth of
# each frame from its rendered pose instead of asking Gazebo for a depth image (a depth_camera at the
# stage's render size took the world from 30.5 frames a second at 1.0x real time to 9.6 at 0.31x,
# 2026-10-14). The backdrop is the analytic sphere (the mesh is a 128 x 64 UV sphere: 1.4 cm off at
# 45 m); the drone's own plate is out of the camera's view and left out.

def _gz_to_ned(P, pose):
    """Model-frame points (n, 3: x, y, z, Gazebo's) at a model pose (n, e, d, yaw_gz) -> NED."""
    import numpy as np
    n, e, d, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    P = np.asarray(P, float)
    gx = c * P[:, 0] - s * P[:, 1] + n
    gy = s * P[:, 0] + c * P[:, 1] - e
    gz = P[:, 2] - d
    return np.stack([gx, -gy, -gz], 1)


def _mesh_tris(mesh):
    """venue_assets.Mesh -> (n, 3, 3) triangles, model frame."""
    import numpy as np
    out = []
    for pos, _nor, _tex, idx in mesh.prims.values():
        P = np.asarray(pos, float)
        I = np.asarray(idx, int).reshape(-1, 3)
        out.append(P[I])
    return np.concatenate(out, 0) if out else np.zeros((0, 3, 3))


def _box_tris(lo, hi):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import venue_assets as va
    m = va.Mesh()
    m.box("b", lo, hi)
    return _mesh_tris(m)


def stage_scene(bundle, look="plain", venue=VENUE_DIR, signs=True):
    """The scene for camera_stage.hpp Scene: {tri: flat floats, mesh_first, mesh_count, mesh_box,
    floor: false (it is a mesh), sphere, sphere_c, sphere_r, far_m}. One mesh a gate, a sign, the floor."""
    import numpy as np
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import venue_assets as va
    meshes = []
    for g in bundle["est"]["gates"]:
        n, e, d = (float(x) for x in g["p"])
        yaw = -math.atan2(float(g["axis"][1]), float(g["axis"][0]))
        if look == "venue":
            T = _mesh_tris(va.gate_mesh(stand=gate_mesh_name(g["p"], g.get("mesh")) == "gate.gltf"))
        else:
            size = bundle["sim"]["gate"]
            OUTER, INNER, DEPTH = float(size["outer"]), float(size["inner"]), float(size["depth"])
            w = (OUTER - INNER) / 2.0
            off = INNER / 2.0 + w / 2.0
            T = np.concatenate([_box_tris((x - sx / 2, y - sy / 2, z - sz / 2), (x + sx / 2, y + sy / 2, z + sz / 2))
                                for (x, y, z), (sx, sy, sz) in (((0, 0, off), (DEPTH, OUTER, w)), ((0, 0, -off), (DEPTH, OUTER, w)),
                                                                ((0, off, 0), (DEPTH, w, INNER)), ((0, -off, 0), (DEPTH, w, INNER)))], 0)
        meshes.append(_gz_to_ned(T.reshape(-1, 3), (n, e, d, yaw)).reshape(-1, 3, 3))
    if look == "venue" and signs and os.path.exists(os.path.join(venue, "signs.json")):
        for sg in json.load(open(os.path.join(venue, "signs.json"), encoding="utf-8"))["signs"]:
            T = _mesh_tris(va.sign_mesh(sg["w"], sg["h"]))
            meshes.append(_gz_to_ned(T.reshape(-1, 3), (sg["n"], sg["e"], 0.0, -math.radians(sg["facing_deg"]))).reshape(-1, 3, 3))
    if look == "venue":
        ps = [g["p"] for g in bundle["est"]["gates"]]
        cn = (min(q[0] for q in ps) + max(q[0] for q in ps)) / 2.0
        ce = (min(q[1] for q in ps) + max(q[1] for q in ps)) / 2.0
        half, sphere, centre = BACKDROP_R, True, [cn, ce, -1.35]
    else:
        half, sphere, centre = 100.0, False, [0.0, 0.0, 0.0]
    F = np.array([[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]], float)
    meshes.append(np.stack([F[[0, 1, 2]], F[[0, 2, 3]]], 0))       # the floor (centred on the world's origin, as Gazebo's plane)
    first, count, box, tri = [], [], [], []
    k = 0
    for T in meshes:
        first.append(k)
        count.append(len(T))
        k += len(T)
        flat = T.reshape(-1, 3)
        box.extend(flat.min(0).tolist() + flat.max(0).tolist())
        tri.extend(T.reshape(-1).tolist())
    return dict(tri=tri, mesh_first=first, mesh_count=count, mesh_box=box, floor=False, sphere=sphere,
                sphere_c=centre, sphere_r=BACKDROP_R, far_m=200.0)


def stage_file(bundle, path, look="plain", venue=VENUE_DIR, signs=True, sensor=True, exposure_ms=None, match_flight_sharpness=True,
               flight_sharpness_fit=None):
    """The relay's stage file (JSON): lens, pinhole, mount, shutter, sensor, scene. `exposure_ms` None: the stage's
    default, camera_stage.EXPOSURE_MS (2 ms, the flown pin, since 2026-10-18; 3.5 ms for part of 2026-12-06; 0.1 before).
    `match_flight_sharpness` (default True, whatever the drone): the sensor carries the one fit, camera_stage.flight_sharpness_load
    (`flight_sharpness_fit` None: camera_stage.FLIGHT_SHARPNESS_FIT); a fit that cannot be read, or the setting on without the
    sensor model, raises (the run refuses to start). False leaves it out."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import camera_stage as cs
    import sim_camera
    if match_flight_sharpness and not sensor:
        raise RuntimeError("gazebo_world: match_flight_sharpness is on but the stage has no sensor model to apply it in: turn it off "
                           "explicitly too (--stage-match-flight-sharpness false; gazebo.launch.py stage_match_flight_sharpness:=false)")
    fs = cs.flight_sharpness_load(flight_sharpness_fit or cs.FLIGHT_SHARPNESS_FIT) if match_flight_sharpness else None
    cam = sim_camera.Camera.from_bundle(bundle)
    render = cam.render_pinhole(margin_deg=cs.STAGE_MARGIN_DEG)
    doc = dict(lens=cs.lens_dict(cam), pinhole=cs.pinhole_dict(render), tilt_rad=float(cam.tilt),
               lever_body=[float(x) for x in cam.lever], readout_ms=cs.READOUT_MS,
               exposure_ms=cs.EXPOSURE_MS if exposure_ms is None else float(exposure_ms),
               sensor=cs.sensor_dict(flight_sharpness=fs) if sensor else None,
               scene=stage_scene(bundle, look, venue, signs))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f)
    return cam, render


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True, help="the configuration bundle (tools/ros2/bundle.py --out)")
    ap.add_argument("--out", required=True, help="the .sdf file to write")
    ap.add_argument("--distort-map", default=None,
                    help="with a calibrated camera: write the relay's distortion map here (image_source_node distort_map:=)")
    ap.add_argument("--look", choices=LOOKS, default="plain",
                    help="plain: red boxes, bright, no shadows; venue: the measured gates, light and backdrop")
    ap.add_argument("--venue", default=VENUE_DIR, help="the venue look's assets (venue_assets.py)")
    ap.add_argument("--no-signs", action="store_true", help="venue look without the floor signs (signs.json)")
    ap.add_argument("--stage", default=None,
                    help="the camera stage (image_source_node stage:=true): render its wider pinhole and write its file here "
                         "(lens, pinhole, mount, shutter, sensor, the scene's triangles)")
    ap.add_argument("--stage-no-sensor", action="store_true", help="the stage file without the sensor model (lens, shutter, exposure only)")
    ap.add_argument("--stage-exposure-ms", type=float, default=None,
                    help="the stage file's exposure (default camera_stage.EXPOSURE_MS, 2 ms: the flown pin; 15 = the named worst case; "
                         "0.1 = the default before 2026-10-18)")
    ap.add_argument("--stage-match-flight-sharpness", choices=("true", "false"), default="true",
                    help="match flight sharpness (default true, every drone): real flight frames lose sharpness beyond what motion blur "
                         "explains, cause unknown; this makes the sim's frames as sharp as real flight frames (fitted on flight 0135, "
                         "tools/ros2/plant/flight_sharpness_fit.json; missing: refuses). Separate from motion blur, which the stage "
                         "models from the camera's motion during the exposure")
    a = ap.parse_args(argv)
    with open(a.bundle, encoding="utf-8") as f:
        bundle = json.load(f)
    stage = bool(a.stage)
    text = make(bundle, a.look, a.venue, signs=not a.no_signs, stage=stage)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    W, H, hfov, _lens, cam = render_camera(bundle, stage)
    print(f"gazebo_world: {a.out} (world {WORLD}), renders {W} x {H}, hfov {math.degrees(hfov):.2f} deg")
    if stage:
        _c, render = stage_file(bundle, a.stage, a.look, a.venue, signs=not a.no_signs, sensor=not a.stage_no_sensor,
                                exposure_ms=a.stage_exposure_ms, match_flight_sharpness=a.stage_match_flight_sharpness == "true")
        print(f"gazebo_world: {a.stage}: the camera stage's file (render {render[0]} x {render[1]})")
        with open(a.stage, encoding="utf-8") as f:
            fs = (json.load(f).get("sensor") or {}).get("flight_sharpness")
        print("gazebo_world: match_flight_sharpness " + (f"ON ({fs['source']}, sha256 {fs['sha256']})" if fs else "OFF (explicitly)"))
    if a.distort_map and cam is not None:
        import camera_stage
        cam.write_distort_map(a.distort_map, cam.render_pinhole(margin_deg=camera_stage.STAGE_MARGIN_DEG) if stage else None)
        print(f"gazebo_world: {a.distort_map}: the pinhole {W} x {H} -> the camera's distorted {cam.width} x {cam.height}")
        if not os.path.isfile(a.distort_map):
            raise SystemExit(f"gazebo_world: the calibrated camera asks for a distortion map and {a.distort_map} was not written")
    elif a.distort_map and os.path.exists(a.distort_map):
        os.remove(a.distort_map)                      # an ideal pinhole: nothing to distort
    if a.distort_map:                                 # what the launch reads: was a map requested (a calibrated camera), and is it there
        with open(a.distort_map + ".json", "w", encoding="utf-8", newline="\n") as f:
            json.dump(dict(requested=cam is not None, path=a.distort_map if cam is not None else None,
                           why="the bundle's camera is calibrated (distorted)" if cam is not None else "the bundle's camera is the ideal pinhole"), f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
