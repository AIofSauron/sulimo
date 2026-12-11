#!/usr/bin/env python3
"""The simulator's camera stage from Python: the drone camera between Gazebo's render and the
detector (2026-10-14). The model and its arithmetic are C++ (native/sim_camera/camera_stage.hpp,
built by `native/build.sh sim_camera` into flight_client/_sim_camera_native); this module builds
it from the repository's camera and sensor files, so the offline checks and the ROS relay run the
same code with the same numbers.

    stage = CameraStage(sim_camera.Camera.for_drone("gollum"))
    bgr1920, tap960, stats = stage.frame(render_bgr, depth, omega_c, v_c, shutter(), sensor_dict(), frame=k)

WHAT GOES IN. Gazebo renders an ideal global-shutter pinhole (square pixels f = the calibration's
larger focal length, centred) WIDER than the picture -- the real field, 10 % more on each
half-angle, then STAGE_MARGIN_DEG more, because the rolling shutter looks outside the picture by
the rotation over half the readout (800 deg/s x 4.9 ms = 3.9 deg) -- and a depth image from the
same pose (planar depth along the optical axis: Gazebo's depth_camera, checked 2026-10-14 on a wall
5 m out: 4.95000 at the centre and the corners). The motion is the camera's at the render instant,
in the OpenCV camera frame: rolling_shutter.camera_motion of the body's rates and velocity.

WHAT COMES OUT. The 1920 x 1080 picture the IMX477 and the ISP would give at that instant (the
lens, the rolling shutter, the exposure, the sensor, NV12's chroma) and the 960 tap the detector
reads (cv2.resize INTER_LINEAR). Not the codec: the board's tap is before the encoder.

WHY C++ AND WHERE: docs/architecture/ros2.md "The camera stage". In short: the relay
(image_source_node) already owns the picture between Gazebo and the detector and its stamp; the
warp rasterizes ~4 M triangles a frame, which numpy cannot do at the camera's rate.
"""
import hashlib
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(REPO, "flight_client")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sim_camera as sc  # noqa: E402

STAGE_MARGIN_DEG = 5.0             # deg past the 10 % margin, on every side of the render
READOUT_MS = 9.8                   # Gollum's IMX477 at 30 fps, from 0185's footage (CI 7.6-11.4); rolling_shutter.py
# THE EXPOSURE: 2 ms, the camera's pin (FLOWN_EXPOSURE_MS: PQ1 onboard/sysid_logger.yaml camera.argus_props
# exposuretimerange='2000000 2000000', tnr-mode=0 ee-mode=0; every flight's pipeline and the day-one bundle's), PLUS
# MATCH FLIGHT SHARPNESS (2026-12-06; named and made one setting for every drone 2026-12-07):
#   Real flight frames lose sharpness beyond what motion blur explains, cause unknown; this setting makes the sim's frames as
#   sharp as real flight frames (fitted on flight 0135). It is separate from motion blur, which the stage models from the
#   camera's motion during the exposure.
#   - measured: real flight frames carry edge spread the 2 ms exposure does not make (on 0185 and 0135, +1.3-3.9 px^2 of
#     edge-spread variance at 1.5-1.9 m/s): with NO rotation, not growing as speed^2 (so no exposure reproduces it: 3.5 and 15 ms
#     both miss its shape), not the codec (H.264 at the recordings' QP 36 does not make it), absent at hover and on the pad;
#   - its mechanism is NOT pinned (forward-flight vibration, airflow, the ISP under motion are open; hover-vs-pass frames at one
#     speed would pin it), so it is modelled as what was measured: a per-frame extra Gaussian, x and y apart, its variance drawn
#     from 0135's distribution (fitted on 0135 ONLY; 0185 held out), scaled by the drone's speed (flight_sharpness_draw below,
#     camera_stage.hpp FlightSharpness);
#   - ONE fit file for every simulated drone, plant/flight_sharpness_fit.json (fitted on gollum before the airframes were replaced
#     by four identical ones), on by default; a simulator run turns it off only explicitly (gazebo.launch.py
#     stage_match_flight_sharpness:=false), and refuses to start when it is on and the file cannot be read (flight_sharpness_load).
# The stage's exposure moves blur only, never brightness (the sensor's level is venue/sensor_fit.json's, fitted on 0185, whatever
# the exposure; test_camera_stage.py test_exposure_blurs_without_brightening). The named worst case is 15 ms
# (sim/scenarios/course_gazebo_tilt00_lap60_worst_blur.yaml). History: 0.1 ms until 2026-10-18 (augment/exposure_fit.py, which
# under-reads the ladder: EXPOSURE_MS_OLD); 2 ms, the pin, from 2026-10-18 (diagnostics/2026-10-18_sim_exposure_2ms/); 3.5 ms for
# part of 2026-12-06, a stand-in for that edge-spread excess (diagnostics/2026-12-06_sim_exposure_flown/), withdrawn the same day.
EXPOSURE_MS = 2.0
FLOWN_EXPOSURE_MS = 2.0            # the camera's pin (argus exposuretimerange), and the sensor fit's reference (exposure_gain)
EXPOSURE_MS_OLD = 0.1              # the stage's default until 2026-10-18 (an under-reading fit, see above)
SENSOR_FILE = os.path.join(HERE, "venue", "sensor_fit.json")
FLIGHT_SHARPNESS_FIT = os.path.join(HERE, "plant", "flight_sharpness_fit.json")   # match flight sharpness: the one fit (above)
FLIGHT_SHARPNESS_KEYS = ("speed_mps", "level", "u", "var_x", "var_y")
TAP_WIDTH = 960


def native():
    import _sim_camera_native
    return _sim_camera_native


def lens_dict(cam):
    """The real camera for the C++: K, the five coefficients, and its field (sim_camera.project's
    rule: r^2 up to 1.2 x the picture corner's)."""
    k1, k2, p1, p2, k3 = (float(x) for x in cam.dist)
    return dict(w=cam.width, h=cam.height, fx=float(cam.K[0, 0]), fy=float(cam.K[1, 1]), cx=float(cam.K[0, 2]),
                cy=float(cam.K[1, 2]), k1=k1, k2=k2, p1=p1, p2=p2, k3=k3, r2_max=1.2 * cam.field_norm_cached()[4])


def pinhole_dict(render):
    W, H, f, cx, cy, _hfov = render
    return dict(w=int(W), h=int(H), f=float(f), cx=float(cx), cy=float(cy))


def shutter(readout_ms=READOUT_MS, exposure_ms=EXPOSURE_MS, t_offset_ms=0.0, **kw):
    """The shutter as the C++ takes it (camera_stage.hpp Shutter; the other keys are its fields)."""
    d = dict(readout_s=readout_ms * 1e-3, exposure_s=exposure_ms * 1e-3, t_offset_s=t_offset_ms * 1e-3)
    d.update(kw)
    return d


GAIN_MODES = ("fixed", "ae", "manual")
REF_GAIN = 4.0          # ASSUMED analogue x ISP gain at the fit's 2 ms in the venue's light (not measured: no gain log)
GAIN_RANGE = (1.0, 64.0)  # argus gainrange '1 16' x ispdigitalgainrange '1 4' (onboard/sysid_logger.yaml camera.argus_props)


def exposure_gain(exposure_ms, mode="fixed", ref_exposure_ms=FLOWN_EXPOSURE_MS, ref_gain=REF_GAIN, gain_range=GAIN_RANGE):
    """(signal gain, noise gain) for a frame exposed `exposure_ms` against the sensor fit, which was made at the flown
    2 ms (venue/sensor_fit.json, 0185). The fit's noise a lin + b holds at the fit's gain; the camera's analogue gain g
    scales shot noise's variance by g and read noise's by g^2 (sensor_dict(noise_gain=)).

      fixed   (the default; every render before 2026-10-23) the picture's brightness and noise do not depend on the
              exposure: (1, 1).
      ae      the board's auto-exposure holds the brightness by gain (argus gainrange 1-16, ISP 1-4, the exposure pinned):
              gain g = ref_gain x ref / exposure, within gain_range; what the gain cannot absorb brightens (or darkens) the
              picture. Signal (exposure / ref) x (g / ref_gain), noise g / ref_gain. A 12.5 ms frame: less noise, same
              brightness (until the gain floor).
      manual  the gain pinned at the fit's: the signal scales with the exposure (clipping at white), the noise per DN
              unchanged: (exposure / ref, 1)."""
    if mode not in GAIN_MODES:
        raise ValueError(f"gain mode is one of {GAIN_MODES}, not {mode!r}")
    if mode == "fixed":
        return 1.0, 1.0
    k = float(exposure_ms) / float(ref_exposure_ms)
    if mode == "manual":
        return k, 1.0
    g = min(max(ref_gain / k, gain_range[0]), gain_range[1])
    return k * g / ref_gain, g / ref_gain


def flight_sharpness_load(path=FLIGHT_SHARPNESS_FIT):
    """Match flight sharpness's fit (the knots the C++ takes, plus `source` and `sha256`, records only). The same file for every
    drone. A file that is missing, unreadable or lacks a knot list raises RuntimeError saying so: a run with the setting on
    refuses to start rather than run without it."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
        d = json.loads(raw.decode("utf-8"))
        out = {k: [float(x) for x in d[k]] for k in FLIGHT_SHARPNESS_KEYS}
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise RuntimeError(f"match_flight_sharpness is on but its fit file {path} cannot be read ({type(e).__name__}: {e}). The run "
                           "refuses to start without it: restore the file, or turn the setting off explicitly "
                           "(gazebo.launch.py stage_match_flight_sharpness:=false)") from e
    out["source"] = os.path.relpath(os.path.abspath(path), REPO).replace(os.sep, "/")
    out["sha256"] = hashlib.sha256(raw).hexdigest()
    return out


_M64 = (1 << 64) - 1


def flight_sharpness_u(seed, frame):
    """This frame's u in (0, 1): camera_stage.cpp flight_sharpness_u (splitmix64 of seed and frame, the top 53 bits, centred;
    the stream constant is the one of 2026-12-06, so every draw is as before)."""
    x = (int(seed) * 0xD1342543DE82EF95 + int(frame) + 0x464C494748542D42) & _M64
    z = (x + 0x9E3779B97F4A7C15) & _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    z ^= z >> 31
    return ((z >> 11) + 0.5) / 9007199254740992.0


def flight_sharpness_draw(fs, speed_mps, seed, frame):
    """(extra var x, extra var y), px^2 at the lens: camera_stage.cpp flight_sharpness_draw's twin (0, 0 for fs None)."""
    if not fs:
        return 0.0, 0.0
    lev = float(np.interp(float(speed_mps), fs["speed_mps"], fs["level"]))
    if not lev > 0:
        return 0.0, 0.0
    u = flight_sharpness_u(seed, frame)
    return lev * float(np.interp(u, fs["u"], fs["var_x"])), lev * float(np.interp(u, fs["u"], fs["var_y"]))


def frame_sensor(sensor, speed_mps=0.0, frame=0):
    """The dict the C++ takes for one frame: `sensor` without its records (`source`, `flight_sharpness`), and, when it carries
    `flight_sharpness`, this frame's draw at the drone's speed as extra_var_x / extra_var_y (image_source_node does the same)."""
    if not sensor:
        return None
    s = {k: v for k, v in sensor.items() if k not in ("source", "flight_sharpness")}
    fs = sensor.get("flight_sharpness")
    if fs:
        s["extra_var_x"], s["extra_var_y"] = flight_sharpness_draw(fs, speed_mps, int(sensor.get("seed", 0)), frame)
    return s


def sensor_dict(path=SENSOR_FILE, seed=0, yuv420=True, noise=True, chroma_noise=False, gain=1.0, noise_gain=1.0,
                vignette=0.0, flight_sharpness=None):
    """sensor_sim.Sensor.load's model as the C++ takes it. `noise` False: no random term at all (the
    PSF, the tone curve, the chroma blur and the 4:2:0 stay). `chroma_noise`: the 9009 fit's Cr/Cb
    noise from the file, OFF by default -- it overshoots 0185 and was not accepted as the package of
    record (ros2.md "Chroma noise (9009)"); the record (9007) is the PSF, a_pre and the chroma blur.

    OPTIONS (2026-10-23, default off; at their defaults the dict, hence every picture, is exactly as before):
    `gain` the signal's scale above black against the fit (exposure_gain's first), `noise_gain` the analogue gain
    against the fit's (its second: a x g, b x g^2, the per-channel variances x g, the chroma noise's std x sqrt(g)),
    `vignette` the radial fall-off at the picture's corner (0.3: the corners at 70 %; the ISP's lens shading
    correction removes most of a real lens's, so this is a what-if).

    `flight_sharpness` (2026-12-06): match flight sharpness's fit (flight_sharpness_load()), carried as `flight_sharpness`;
    drawn per frame from the drone's speed (frame_sensor). None (this function's default, for offline checks): no such term.
    A simulator run's stage file always states it (gazebo_world.stage_file: on unless turned off explicitly)."""
    d = json.load(open(path, encoding="utf-8"))
    out = dict(gamma=float(d.get("gamma", 1.2411892385014884)), beta=float(d.get("beta", 0.0153126705853613)),
               psf_sigma=float(d.get("psf_sigma_px", 0.0)), a=float(d.get("a_pre", 0.0)) if noise else 0.0,
               b=float(d.get("b_pre", 0.0)) if noise else 0.0, chroma_sigma=float(d.get("chroma_sigma_px", 0.0)),
               yuv420=bool(yuv420), seed=int(seed))
    cn = d.get("chroma_noise")
    if noise and chroma_noise and cn:
        out.update(cn_sigma=float(cn["sigma_px"]), cn_levels=[float(x) for x in cn["levels"]],
                   cn_cr=[float(x) for x in cn["cr_std"]], cn_cb=[float(x) for x in cn["cb_std"]])
    rn = d.get("rgb_noise")
    if noise and rn:
        out.update(rn_sigma=float(rn.get("sigma_px", 0.0)), rn_levels=[float(x) for x in rn["levels"]],
                   rn_var_b=[float(x) for x in rn["var"]["B"]], rn_var_g=[float(x) for x in rn["var"]["G"]],
                   rn_var_r=[float(x) for x in rn["var"]["R"]])
    if noise_gain != 1.0:
        g = float(noise_gain)
        out["a"], out["b"] = out["a"] * g, out["b"] * g * g
        for k in ("rn_var_b", "rn_var_g", "rn_var_r"):
            if k in out:
                out[k] = [x * g for x in out[k]]
        for k in ("cn_cr", "cn_cb"):
            if k in out:
                out[k] = [x * math.sqrt(g) for x in out[k]]
        out["noise_gain"] = g          # a record only (the C++ reads a, b and the tables)
    if gain != 1.0:
        out["gain"] = float(gain)
    if vignette != 0.0:
        out["vignette"] = float(vignette)
    if flight_sharpness:
        out["flight_sharpness"] = dict(flight_sharpness)
    out["source"] = os.path.relpath(path, REPO).replace(os.sep, "/")
    return out


def camera_motion(omega_body, v_body, cam):
    """(omega_c, v_c) in the OpenCV camera frame from the body's rates (FRD, rad/s) and the CG's
    velocity in the body (m/s): rolling_shutter.camera_motion with the camera's tilt and lever arm
    (the centre moves at v + omega x lever)."""
    import rolling_shutter as rs
    hint = rs.MotionHint(0.0, tuple(float(x) for x in omega_body), tuple(float(x) for x in v_body))
    w, v = rs.camera_motion(hint, cam.tilt, cam.lever)
    return np.array(w, float), np.array(v, float)


def camera_motion_full(omega_body, v_body, alpha_body, a_body, cam):
    """The camera's motion to second order (camera_stage.hpp Motion), OpenCV camera frame: omega,
    the centre's velocity v + omega x r, the angular acceleration, and the centre's acceleration
    a + alpha x r + omega x (omega x r) (r the lever arm; a the CG's world acceleration in the body)."""
    import rolling_shutter as rs
    w = np.asarray(omega_body, float)
    al = np.asarray(alpha_body, float)
    r = np.asarray(cam.lever, float)
    vc = np.asarray(v_body, float) + np.cross(w, r)
    ac = np.asarray(a_body, float) + np.cross(al, r) + np.cross(w, np.cross(w, r))
    cv = lambda x: np.array(rs.body_to_cv(x, cam.tilt), float)  # noqa: E731
    return dict(omega=cv(w), v=cv(vc), alpha=cv(al), accel=cv(ac))


def _m(x):
    return [] if x is None else [float(c) for c in x]


class CameraStage:
    """The stage for one camera: the render it expects (`render`, sim_camera.render_pinhole's tuple)
    and the C++ object."""

    def __init__(self, cam, margin_deg=STAGE_MARGIN_DEG, render=None, threads=0):
        self.cam = cam
        self.render = render or cam.render_pinhole(margin_deg=margin_deg)
        self.map_x, self.map_y = cam.distort_map(self.render)
        self.lens, self.pin = lens_dict(cam), pinhole_dict(self.render)
        self.native = native().Stage(self.lens, self.pin, self.map_x, self.map_y, threads)

    def source_map(self, depth, omega_c, v_c, sh, e=0.0, alpha_c=None, accel_c=None):
        return self.native.source_map(np.ascontiguousarray(depth, np.float32), list(map(float, omega_c)),
                                      list(map(float, v_c)), sh, float(e), _m(alpha_c), _m(accel_c))

    def forward_points(self, uv, depth, omega_c, v_c, sh, e=0.0, alpha_c=None, accel_c=None):
        """Render pixels (n, 2) at depths (n,) -> where the output shows them at their own row time,
        (n, 3) u, v, z (NaN unseen)."""
        out, _it = self.native.forward_points(np.asarray(uv, float).reshape(-1, 2), np.asarray(depth, float).reshape(-1),
                                              list(map(float, omega_c)), list(map(float, v_c)), sh, float(e), _m(alpha_c),
                                              _m(accel_c))
        return out

    def expose(self, render_bgr, depth, omega_c, v_c, sh, gamma=None, beta=None, alpha_c=None, accel_c=None):
        import sensor_sim as ss
        return self.native.expose(np.ascontiguousarray(render_bgr, np.uint8), np.ascontiguousarray(depth, np.float32),
                                  list(map(float, omega_c)), list(map(float, v_c)), sh,
                                  ss.GAMMA if gamma is None else gamma, ss.BETA if beta is None else beta, _m(alpha_c), _m(accel_c))

    def frame(self, render_bgr, depth, omega_c, v_c, sh, sensor, frame=0, tap_width=TAP_WIDTH, alpha_c=None, accel_c=None,
              speed_mps=0.0):
        """(the 1920 picture, the tap, stats): expose, then the sensor (None: T straight back,
        rounded), then the tap. `speed_mps`: the drone's speed, for a sensor with flight_sharpness."""
        N = native()
        lin, st = self.expose(render_bgr, depth, omega_c, v_c, sh,
                              sensor.get("gamma") if sensor else None, sensor.get("beta") if sensor else None, alpha_c, accel_c)
        if sensor:
            out = N.apply_sensor(lin, frame_sensor(sensor, speed_mps, int(frame)), int(frame), self.native.threads)
        else:
            import sensor_sim as ss
            out = N.to_uint8(lin, ss.GAMMA, ss.BETA)
        return out, (N.tap(out, tap_width) if tap_width else out), st


class GpuCameraStage:
    """The same stage on CUDA (native/sim_camera/cuda): single precision, the depth either given or
    ray-cast from the scene (gazebo_world.py's scene file), the sensor on the GPU too. The CPU
    CameraStage above is its reference (test_camera_stage.py, "the GPU against the CPU")."""

    def __init__(self, cam, margin_deg=STAGE_MARGIN_DEG, render=None, scene=None):
        ok, why = native().gpu_available()
        if not ok:
            raise RuntimeError(f"camera_stage: no GPU stage ({why})")
        self.cam = cam
        self.render = render or cam.render_pinhole(margin_deg=margin_deg)
        self.map_x, self.map_y = cam.distort_map(self.render)
        self.lens, self.pin = lens_dict(cam), pinhole_dict(self.render)
        self.native = native().GpuStage(self.lens, self.pin, self.map_x, self.map_y)
        if scene is not None:
            self.native.set_scene(scene)

    def set_depth(self, depth):
        self.native.set_depth(np.ascontiguousarray(depth, np.float32))

    def scene_depth(self, R_wc, c):
        """The depth of the scene from a camera whose OpenCV axes in the NED world are R_wc's columns."""
        self.native.scene_depth([float(x) for x in np.asarray(R_wc, float).reshape(9)], [float(x) for x in c])
        return self.native.depth()

    def source_map(self, omega_c, v_c, sh, e=0.0, alpha_c=None, accel_c=None):
        return self.native.source_map(list(map(float, omega_c)), list(map(float, v_c)), sh, float(e), _m(alpha_c), _m(accel_c))

    def expose(self, render_bgr, omega_c, v_c, sh, gamma=None, beta=None, alpha_c=None, accel_c=None):
        import sensor_sim as ss
        return self.native.expose(np.ascontiguousarray(render_bgr, np.uint8), list(map(float, omega_c)), list(map(float, v_c)), sh,
                                  ss.GAMMA if gamma is None else gamma, ss.BETA if beta is None else beta, _m(alpha_c), _m(accel_c))

    def frame(self, render_bgr, omega_c, v_c, sh, sensor, frame=0, tap_width=TAP_WIDTH, alpha_c=None, accel_c=None, speed_mps=0.0):
        s = frame_sensor(sensor, speed_mps, int(frame))
        out, st = self.native.frame(np.ascontiguousarray(render_bgr, np.uint8), list(map(float, omega_c)), list(map(float, v_c)), sh,
                                    s, int(frame), _m(alpha_c), _m(accel_c))
        return out, (native().tap(out, tap_width) if tap_width else out), st


def stage_world_note(cam, margin_deg=STAGE_MARGIN_DEG):
    W, H, f, _cx, _cy, hfov = cam.render_pinhole(margin_deg=margin_deg)
    vf = 2 * math.degrees(math.atan((H / 2) / f))
    return f"{W} x {H} at f {f:.2f} (hfov {math.degrees(hfov):.2f}, vfov {vf:.2f} deg)"
