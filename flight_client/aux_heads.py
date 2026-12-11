"""Auxiliary learned heads run IN THE DETECTOR'S OWN PROCESS on the board: the out-of-frame (amodal) fallback today,
the close-range pose head next. DET_NET_AUX_ONBOARD (params.yaml, default OFF) turns it on, in --gate-detector learned only.

    LearnedStage.observe (gate_net), on a frame whose published list has no range-trusted sighting
      -> AuxSource(img): every head in turn on the SAME tap the main net saw (no second camera reader, no extra process)
           AuxHead.detect(tap) -> rows in gate_net.AUX_SOURCE's shape (uv8 tap px, flag, score, range_m, rel_sigma,
                                  accepted, t, R, cov_t, cov_n_deg, idx, head)
      -> gate_net's own pick and publish rules (aux_pose_pick / aux_pose_observation, aux_pick / aux_gate_corners), unchanged.

A HEAD is: a graph (ONNX for `ort`, a TensorRT engine for `trt`), a spec <model>.aux.json written when the graph is exported
(tools/amodal_corners/export_onboard.py: the head's name, its input, its decode constants, the training camera) and a class in
HEADS that turns the graph's raw outputs into rows. The graph runs on a BACKEND:

    trt   TensorRT through _gate_net_native.TrtEngine (native/gate_net/gate_net_native.cpp: the main net's TrtRunner, enqueueV3 on
          its own CUDA stream; float32 I/O, FP16 inside). The board. The engine is built ON THE BOARD from the ONNX
          (onboard/net_engine.py build X.onnx --decode none), which copies the spec beside it.
    ort   onnxruntime: the CUDA provider when the installed onnxruntime has it (onnxruntime-gpu on the board), else the CPU.
          The reference and the fallback.

A second head (the close-range pose head) plugs in as one more AuxHead subclass in HEADS, with its own spec `head` name;
AuxSource runs the heads in the configured order and concatenates their rows (each tagged `head`), so gate_net's picks see one list.

THE CAMERA. build_head gives every head the same DroneCamera (AuxHead.camera): the drone's own calibration as gate_detector has
it in this process (camera_model: calibration/<AIGP_DRONE>/camera_intrinsics.json, scaled to the tap by DET_CALIB_FRAME_W), the
one the main net and V3 solve with. It is used only where geometry is solved (the picture px -> ray of the PnP); the network
input is the tap resized onto the canvas with no undistortion, so it stays what the graph was trained on whatever the camera.

AmodalCorners reproduces tools/sim_racing/amodal_server.py's detect() exactly (the server is torch; this is numpy + cv2, what the
board has): the tap made 640 x 360 (INTER_AREA), the 640 x 384 canvas (grey 114, the picture at row 12), RGB / 255; the decode of
tools/amodal_corners/model.decode (heatmap peaks over a 3 x 3 max, top 8, score >= 0.25; corners, sigmas, flags at the peak's cell);
the planar PnP with covariance of tools/amodal_corners/pose.solve on the corners not flagged behind (sigma x the temperature 2.0)
through tools/amodal_corners/camera.GateCamera's unprojection (its linear continuation beyond the picture) with the head's
camera -- the server's training camera (camera_gollum_1920.json) when constructed without one; accepted when rel_sigma <= 0.0868.
The departures: the camera in flight (the drone's, above), and `pnp_min_score`: a detection under it gets no PnP (its row is unposed) -- gate_net's
picks never take one under AUX_MIN_SCORE, so with pnp_min_score <= AUX_MIN_SCORE the PUBLISHED sightings are identical (test:
tools/amodal_corners/onboard_equivalence.py) and the PnP time goes only to detections that can be used.
"""
import json
import math
import os
import time
from abc import ABC, abstractmethod

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


class AuxConfigError(ValueError):
    """A refusal at construction (missing model or spec, sha mismatch, unknown head or backend, wrong shapes)."""


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve(path):
    p = os.path.expanduser(str(path))
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def load_spec(model_path):
    """<model>.aux.json: the head's spec, written at export and copied beside the engine at build."""
    p = model_path + ".aux.json"
    if not os.path.isfile(p):
        raise AuxConfigError("%s: no spec %s (tools/amodal_corners/export_onboard.py writes it beside the ONNX; "
                             "onboard/net_engine.py build copies it beside the engine)" % (model_path, p))
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


# ------------------------------------------------------------------ backends ----------
class Backend(ABC):
    name = None

    def __init__(self, path):
        self.path = path

    @abstractmethod
    def run(self, x):
        """x float32 (1, 3, H, W) -> {output name: float32 array}."""

    @abstractmethod
    def describe(self):
        pass


class OrtBackend(Backend):
    name = "ort"

    def __init__(self, path, threads=4, providers=None):
        super().__init__(path)
        if not path.endswith(".onnx"):
            raise AuxConfigError("aux backend ort runs an .onnx graph, not %s" % path)
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise AuxConfigError("aux backend ort: onnxruntime is not importable (%s)" % e)
        avail = ort.get_available_providers()
        want = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]
        use = [p for p in want if p in avail] or ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(threads))
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, sess_options=so, providers=use)
        self.inp = self.sess.get_inputs()[0].name
        self.input_shape = tuple(self.sess.get_inputs()[0].shape)
        self.outs = [o.name for o in self.sess.get_outputs()]
        self.version = "onnxruntime %s %s" % (ort.__version__, self.sess.get_providers()[0])

    def run(self, x):
        return dict(zip(self.outs, self.sess.run(None, {self.inp: x})))

    def describe(self):
        return dict(backend=self.name, model=self.path, runtime=self.version, input=list(self.input_shape))


class TrtBackend(Backend):
    name = "trt"

    def __init__(self, path):
        super().__init__(path)
        if not path.endswith((".engine", ".plan")):
            raise AuxConfigError("aux backend trt runs a TensorRT .engine, not %s" % path)
        try:
            import _gate_net_native as gnn
        except ImportError as e:
            raise AuxConfigError("aux backend trt: _gate_net_native is not built (%s) -- native/build.sh gate_net" % e)
        if not hasattr(gnn, "TrtEngine"):
            raise AuxConfigError("aux backend trt: this _gate_net_native has no TrtEngine (built before the aux heads): "
                                 "rebuild native/build.sh gate_net")
        sc = path + ".json"
        if os.path.isfile(sc):
            with open(sc, encoding="utf-8") as fh:
                v = json.load(fh).get("trt_version")
            if v and v != gnn.trt_version():
                raise AuxConfigError("aux engine %s was built by TensorRT %s, this runtime is %s -- rebuild it here"
                                     % (path, v, gnn.trt_version()))
        try:
            self.eng = gnn.TrtEngine(path)
        except (RuntimeError, ValueError) as e:
            raise AuxConfigError("aux engine %s: %s" % (path, e))
        info = self.eng.info()
        self.input_shape = tuple(next(t["shape"] for t in info["tensors"].values() if t["input"]))
        self.version = "TensorRT %s" % gnn.trt_version()

    def run(self, x):
        return self.eng.run(x)

    def describe(self):
        return dict(backend=self.name, model=self.path, runtime=self.version, input=list(self.input_shape),
                    engine=self.eng.info())


BACKENDS = {"ort": OrtBackend, "trt": TrtBackend}


def make_backend(kind, path, threads=4):
    if kind not in BACKENDS:
        raise AuxConfigError("DET_NET_AUX_BACKEND %r: one of %s" % (kind, sorted(BACKENDS)))
    return BACKENDS[kind](path, threads) if kind == "ort" else BACKENDS[kind](path)


# ------------------------------------------------------------------ the camera ----------
class DroneCamera:
    """The camera an aux head SOLVES GEOMETRY with (PnP, bearings): K (3 x 3) for pixels of a width x height frame, OpenCV's
    five coefficients k1 k2 p1 p2 k3 (on normalised coordinates, so independent of the frame size), and where it came from.

    In flight it is the drone's own calibration exactly as the main net and V3 use it: from_detector() reads
    gate_detector.CAMERA_MATRIX / DIST_COEFFS / IMG_W / IMG_H (flight_client/camera_model: calibration/<AIGP_DRONE>/
    camera_intrinsics.json or DET_CALIB_JSON, scaled to the tap by DET_CALIB_FRAME_W, which start_sequence sets to
    --gate-tap-width in the detector's worker). build_head hands the SAME object to every head it builds (AuxHead.camera), so
    the close-range pose head solves with it too. A head's network input never depends on it: the canvas is the tap resized
    (no undistortion, no rectification), so the graph sees what it was trained on and only picture px -> ray changes."""

    def __init__(self, K, dist, width, height, source=None):
        self.K = np.asarray(K, float).reshape(3, 3).copy()
        d = np.asarray(dist if dist is not None else np.zeros(5), float).reshape(-1)
        if d.size > 5 and np.any(d[5:] != 0.0):
            raise AuxConfigError("camera %s: %d distortion coefficients; the aux heads' PnP models k1 k2 p1 p2 k3 only"
                                 % (source, d.size))
        self.dist = np.pad(d, (0, max(0, 5 - d.size)))[:5].copy()
        self.width, self.height = int(width), int(height)
        self.source = source
        if not (self.K[0, 0] > 0 and self.K[1, 1] > 0 and self.width > 0 and self.height > 0):
            raise AuxConfigError("camera %s: not a camera (K %s, %d x %d)" % (source, self.K.tolist(), self.width, self.height))

    @classmethod
    def from_detector(cls, gd=None):
        """The calibration gate_detector (the main net, V3) uses in this process, at the tap's resolution."""
        if gd is None:
            import gate_detector as gd
        return cls(gd.CAMERA_MATRIX, gd.DIST_COEFFS, gd.IMG_W, gd.IMG_H, gd.CALIB_SOURCE or "sim pinhole (DET_CALIB off)")

    @classmethod
    def from_json(cls, path, frame_w=None):
        """calibrate_camera.py's JSON through camera_model.load_calibration, scaled to frames frame_w wide the way
        camera_model scales it for DET_CALIB_FRAME_W (fx fy cx cy x frame_w / width; the coefficients untouched)."""
        import camera_model
        cal = camera_model.load_calibration(path)
        if cal is None:
            raise AuxConfigError("camera calibration %s: absent or unreadable" % path)
        fx, fy, cx, cy, w, h, dist = cal[:7]
        s = float(frame_w) / w if frame_w else 1.0
        return cls([[fx * s, 0.0, cx * s], [0.0, fy * s, cy * s], [0.0, 0.0, 1.0]], dist, int(round(w * s)),
                   int(round(h * s)), path)

    @classmethod
    def from_spec(cls, spec_camera, width=1920, height=1080):
        """The training camera a head's spec carries (camera_gollum_1920.json, 1920 x 1080): amodal_server's."""
        return cls(spec_camera["K"], spec_camera["dist"], width, height, "spec (the training camera)")

    def describe(self):
        return dict(source=self.source, wh=[self.width, self.height], fx=float(self.K[0, 0]), fy=float(self.K[1, 1]),
                    cx=float(self.K[0, 2]), cy=float(self.K[1, 2]), dist=self.dist.tolist())


# ------------------------------------------------------------------ heads ----------
class AuxHead(ABC):
    """One learned head: tap BGR -> rows (gate_net.AUX_SOURCE's shape). self.last_ms: the stage times of the last call.
    self.camera: the DroneCamera its geometry is solved with (build_head: the drone's calibration at the tap)."""
    name = None

    def __init__(self, backend, spec, camera=None):
        if spec.get("head") != self.name:
            raise AuxConfigError("%s: the spec says head %r, this class is %r" % (backend.path, spec.get("head"), self.name))
        self.backend, self.spec = backend, spec
        self.camera = camera
        self.last_ms = {}

    @abstractmethod
    def detect(self, tap_bgr):
        pass

    def describe(self):
        cam = self.camera.describe() if self.camera is not None else None
        return dict(head=self.name, post="c++" if getattr(self, "gnn", None) is not None else "numpy", camera=cam,
                    **self.backend.describe())


# ---- the amodal corners head's camera and PnP: tools/amodal_corners/camera.py and pose.py, verbatim in numpy + cv2 --------
class GateCamera:
    """tools/amodal_corners/camera.GateCamera: a full_w x full_h K (the training camera's 1920 x 1080 by default; a DroneCamera's
    frame through from_camera), five-coefficient distortion continued linearly beyond r_lim, for pictures out_w wide (the
    picture is the frame resized, so picture px -> frame px is one scale)."""
    FULL_W, FULL_H = 1920, 1080

    def __init__(self, K, dist, out_w=640, full_wh=None):
        self.K = np.asarray(K, float).reshape(3, 3)
        self.dist = np.asarray(dist, float).reshape(5)
        self.full_w, self.full_h = (int(v) for v in (full_wh or (self.FULL_W, self.FULL_H)))
        self.scale = out_w / float(self.full_w)
        self.r_lim = 1.0
        K = self.K
        xy = self._undistort_poly(np.array([[(-0.5 - K[0, 2]) / K[0, 0], (-0.5 - K[1, 2]) / K[1, 1]],
                                            [(self.full_w - 0.5 - K[0, 2]) / K[0, 0], (self.full_h - 0.5 - K[1, 2]) / K[1, 1]]]))
        r2 = float(np.max(np.sum(xy ** 2, axis=1)))
        self.r_lim = float(np.sqrt(1.2 * r2))

    @classmethod
    def from_camera(cls, cam, out_w):
        """A DroneCamera, for pictures out_w wide made from its frames."""
        return cls(cam.K, cam.dist, out_w, (cam.width, cam.height))

    def _poly(self, xy):
        k1, k2, p1, p2, k3 = self.dist
        x, y = xy[..., 0], xy[..., 1]
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        return np.stack([x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], -1)

    def _undistort_poly(self, xyd, iters=40):
        k1, k2, p1, p2, k3 = self.dist
        xy = np.asarray(xyd, float).copy()
        for _ in range(iters):
            x, y = xy[..., 0], xy[..., 1]
            r2 = x * x + y * y
            rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
            drad = k1 + 2 * k2 * r2 + 3 * k3 * r2 * r2
            f = self._poly(xy) - xyd
            a = rad + 2 * x * x * drad + 2 * p1 * y + 6 * p2 * x
            b = 2 * x * y * drad + 2 * p1 * x + 2 * p2 * y
            d = rad + 2 * y * y * drad + 6 * p1 * y + 2 * p2 * x
            det = a * d - b * b
            xy = xy - np.stack([(d * f[..., 0] - b * f[..., 1]) / det, (-b * f[..., 0] + a * f[..., 1]) / det], -1)
        return xy

    def _radial_scale(self, r):
        k1, k2, _, _, k3 = self.dist
        r2 = r * r
        return 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3

    def undistort(self, xyd):
        xyd = np.asarray(xyd, float)
        rd = np.linalg.norm(xyd, axis=-1)
        k1, k2, _, _, k3 = self.dist
        rl = self.r_lim
        rad_l = self._radial_scale(rl)
        drad_l = k1 + 2 * k2 * rl ** 2 + 3 * k3 * rl ** 4
        slope = rad_l + 2 * rl * rl * drad_l
        r_d_l = rl * rad_l
        inside = self._undistort_poly(xyd)
        with np.errstate(divide="ignore", invalid="ignore"):
            ext = xyd * ((rl + (rd - r_d_l) / slope) / rd)[..., None]
        return np.where((rd <= r_d_l)[..., None], inside, ext)

    def unproject(self, uv):
        uv = np.asarray(uv, float)
        u, v = (uv[..., 0] + 0.5) / self.scale - 0.5, (uv[..., 1] + 0.5) / self.scale - 0.5
        xyd = np.stack([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1]], -1)
        return self.undistort(xyd)


GATE_OUTER_M, GATE_INNER_M, GATE_DEPTH_HALF_M = 2.69875, 1.4986, 0.05
_HI, _HO = GATE_INNER_M / 2.0, GATE_OUTER_M / 2.0
GATE_MODEL = np.array([[-_HI, -_HI, 0], [_HI, -_HI, 0], [_HI, _HI, 0], [-_HI, _HI, 0],
                       [-_HO, -_HO, 0], [_HO, -_HO, 0], [_HO, _HO, 0], [-_HO, _HO, 0]], float)


def _resid(cv2, rvec, tvec, pts3, pts2):
    proj, _ = cv2.projectPoints(pts3, rvec, tvec, np.eye(3), None)
    return proj.reshape(-1, 2) - pts2


def _jac(cv2, rvec, tvec, pts3):
    _, jac = cv2.projectPoints(pts3, rvec, tvec.reshape(3, 1), np.eye(3), None)
    return jac[:, :6]


def _refine(cv2, rvec, tvec, pts3, xy, w, iters=15):
    rvec, tvec = rvec.reshape(3, 1).astype(float), tvec.reshape(3, 1).astype(float)
    lam = 1e-3
    wr = np.repeat(w, 2)

    def cost(rv, tv):
        r = _resid(cv2, rv, tv, pts3, xy).reshape(-1) * wr
        return float(r @ r)

    c = cost(rvec, tvec)
    for _ in range(iters):
        J = _jac(cv2, rvec, tvec, pts3) * wr[:, None]
        r = _resid(cv2, rvec, tvec, pts3, xy).reshape(-1) * wr
        H = J.T @ J
        step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -J.T @ r)
        rv2, tv2 = rvec + step[:3, None], tvec + step[3:, None]
        c2 = cost(rv2, tv2)
        if c2 < c:
            rvec, tvec, c, lam = rv2, tv2, c2, lam * 0.3
            if np.linalg.norm(step) < 1e-9:
                break
        else:
            lam *= 10.0
    return rvec, tvec


def _normal_cov(cv2, rvec, cov_rot, R):
    J = np.zeros((3, 3))
    base = R[:, 2]
    for i in range(3):
        d = np.zeros(3)
        d[i] = 1e-6
        J[:, i] = (cv2.Rodrigues(rvec.reshape(3) + d)[0][:, 2] - base) / 1e-6
    return J @ cov_rot @ J.T


def solve_pose(cam, uv, use, sigma_px=None):
    """tools/amodal_corners/pose.solve: uv (8, 2) picture px, use (8,) -> dict(R, t, cov_t, cov_n_deg, rms_norm, n) or None."""
    import cv2
    use = np.asarray(use, bool) & np.isfinite(uv).all(1)
    if use.sum() < 4:
        return None
    xy = cam.unproject(uv[use])
    pts3 = GATE_MODEL[use].copy()
    f = float(cam.K[0, 0] * cam.scale)
    best = None
    for side in (0, 1):
        if side == 1 and best is None:
            break
        if side == 1:
            toward = -GATE_DEPTH_HALF_M if (best["R"][:, 2] @ best["t"]) > 0 else GATE_DEPTH_HALF_M
            pts3 = GATE_MODEL[use].copy()
            pts3[:, 2] = toward
        try:
            n_sol, rvecs, tvecs, errs = cv2.solvePnPGeneric(pts3, xy.reshape(-1, 1, 2), np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            return None
        if n_sol == 0:
            return None
        k = int(np.argmin([float(np.mean(_resid(cv2, r, t, pts3, xy) ** 2)) for r, t in zip(rvecs, tvecs)]))
        rvec, tvec = rvecs[k].copy(), tvecs[k].copy()
        w = np.ones(len(pts3)) if sigma_px is None else 1.0 / np.maximum(np.asarray(sigma_px, float)[use] / f, 1e-4)
        rvec, tvec = _refine(cv2, rvec, tvec, pts3, xy, w)
        R = cv2.Rodrigues(rvec)[0]
        best = dict(R=R, t=tvec.reshape(3), rvec=rvec, pts3=pts3, xy=xy, w=w)
    if not np.isfinite(best["t"]).all() or best["t"][2] <= 0:
        return None
    J = _jac(cv2, best["rvec"], best["t"], best["pts3"]) * np.repeat(best["w"], 2)[:, None]
    try:
        cov = np.linalg.inv(J.T @ J + 1e-12 * np.eye(6))
    except np.linalg.LinAlgError:
        cov = np.full((6, 6), np.inf)
    r = _resid(cv2, best["rvec"], best["t"], best["pts3"], best["xy"]) * best["w"][:, None]
    cov_n = _normal_cov(cv2, best["rvec"], cov[:3, :3], best["R"])
    return dict(R=best["R"], t=best["t"], cov_t=cov[3:, 3:], cov_n_deg=float(np.degrees(np.sqrt(max(np.trace(cov_n) / 2.0, 0.0)))),
                rms_norm=float(np.sqrt(np.mean(r ** 2))), n=int(use.sum()))


def _native_post():
    """_gate_net_native when it has the amodal head's C++ post-processing (aux_post.cpp), else None."""
    try:
        import _gate_net_native as gnn
    except ImportError:
        return None
    return gnn if hasattr(gnn, "amodal_solve_pose") and hasattr(gnn, "amodal_prep") else None


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _maxpool3(a):
    p = np.pad(a, 1, mode="constant", constant_values=-np.inf)
    H, W = a.shape
    m = a.copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            np.maximum(m, p[dy:dy + H, dx:dx + W], out=m)
    return m


class AmodalCorners(AuxHead):
    """The amodal corners-outside-the-frame net (tools/amodal_corners, run11): see the module docstring."""
    name = "amodal_corners"
    # the exported graph's six outputs. "sub" (the anchor's sub-cell offset) is decoded into each detection's `sub` but NOTHING on the board
    # or in the tools reads it (no row field, no pick, no pose): kept so the built engines and their equivalence tests stay valid; a re-export
    # may drop it. run11 has no pose head (and this graph exports none). tools/amodal_corners/model.py: CORNER_HEADS, ML_POSE_ESTIMATION.md.
    OUTPUTS = ("heat", "sub", "logscale", "off", "logsig", "flag")

    def __init__(self, backend, spec, pnp_min_score=0.0, native=None, camera=None):
        """native: the canvas and PnP in C++ (_gate_net_native.amodal_prep / amodal_solve_pose, the same numbers ~50x faster);
        None = when the module has them, else numpy; False = numpy (the reference).
        camera: the DroneCamera the PnP unprojects through (build_head: the drone's, at the tap); None = the spec's training
        camera at 1920 x 1080 (amodal_server's numbers: the reference tests and tools). The net's input is the same either way."""
        if camera is None:
            camera = DroneCamera.from_spec(spec["camera"])
        super().__init__(backend, spec, camera)
        gnn = _native_post() if native is not False else None
        if native and gnn is None:
            raise AuxConfigError("native post-processing asked for, _gate_net_native has no amodal_solve_pose (rebuild gate_net)")
        self.gnn = gnn
        self.canvas_w, self.canvas_h = (int(v) for v in spec["canvas_wh"])
        self.pic_w, self.pic_h = (int(v) for v in spec["picture_wh"])
        self.pic_y0 = int(spec["picture_y0"])
        self.pad = int(spec.get("pad_value", 114))
        self.stride = int(spec["stride"])
        self.score_thr = float(spec["score_thr"])
        self.max_det = int(spec["max_det"])
        self.temperature = float(spec["temperature"])
        self.accept_rel_sigma = float(spec["accept_rel_sigma"])
        self.cam = GateCamera.from_camera(self.camera, self.pic_w)
        self._tap_warned = False
        self.pnp_min_score = float(pnp_min_score)
        shp = tuple(int(v) for v in backend.input_shape)
        if shp != (1, 3, self.canvas_h, self.canvas_w):
            raise AuxConfigError("%s: input %s, the spec says (1, 3, %d, %d)" % (backend.path, shp, self.canvas_h, self.canvas_w))
        self._canvas = np.full((self.canvas_h, self.canvas_w, 3), self.pad, np.uint8)

    def preprocess(self, tap_bgr):
        if self.gnn is not None:
            return self.gnn.amodal_prep(np.ascontiguousarray(tap_bgr), self.pic_w, self.pic_h, self.canvas_w, self.canvas_h,
                                        self.pic_y0, self.pad)
        return self.preprocess_py(tap_bgr)

    def solve(self, uv, use, sig):
        if self.gnn is not None:
            c = self.cam
            return self.gnn.amodal_solve_pose(c.K, c.dist, c.r_lim, c.scale, np.ascontiguousarray(uv, np.float64),
                                              np.ascontiguousarray(use, bool), np.ascontiguousarray(sig, np.float64))
        return solve_pose(self.cam, uv, use, sig)

    def preprocess_py(self, tap_bgr):
        import cv2
        h, w = tap_bgr.shape[:2]
        small = cv2.resize(tap_bgr, (self.pic_w, self.pic_h), interpolation=cv2.INTER_AREA) if (w, h) != (self.pic_w, self.pic_h) \
            else tap_bgr
        c = self._canvas
        c[self.pic_y0:self.pic_y0 + self.pic_h] = small
        x = c[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / np.float32(255.0)
        return np.ascontiguousarray(x)

    def decode(self, out):
        """model.decode for one picture (the heads used by the server: no line heads) -> list of dict(score, corners (8, 2)
        float32 picture px, sigma_px (8,) float32, flag_prob (8, 4))."""
        heat = _sigmoid(np.asarray(out["heat"], np.float32)[0, 0])
        H, W = heat.shape
        keep = np.where(heat == _maxpool3(heat), heat, np.float32(0.0)).reshape(-1)
        k = min(self.max_det, H * W)
        idx = np.argsort(-keep, kind="stable")[:k]
        sub, logscale = np.asarray(out["sub"], np.float32)[0], np.asarray(out["logscale"], np.float32)[0]
        off, logsig = np.asarray(out["off"], np.float32)[0], np.asarray(out["logsig"], np.float32)[0]
        flag = np.asarray(out["flag"], np.float32)[0]
        S, y0 = self.stride, self.pic_y0
        dets = []
        for i in idx:
            s = float(keep[i])
            if s < self.score_thr:
                break
            cy, cx = divmod(int(i), W)
            scale = float(np.exp(logscale[cy, cx]))
            o = off[:, :, cy, cx]
            cxp, cyp = (cx + 0.5) * S - 0.5, (cy + 0.5) * S - 0.5 - y0
            corners = np.stack([np.float32(cxp) + o[:, 0] * np.float32(scale), np.float32(cyp) + o[:, 1] * np.float32(scale)], -1)
            sig = np.exp(logsig[:, cy, cx]) * np.float32(scale)
            fl = flag[:, :, cy, cx].astype(np.float64)
            e = np.exp(fl - fl.max(-1, keepdims=True))
            dets.append(dict(score=s, corners=corners.astype(np.float32), sigma_px=sig.astype(np.float32),
                             flag_prob=e / e.sum(-1, keepdims=True), sub=(float(sub[0, cy, cx]), float(sub[1, cy, cx]))))
        return dets

    def rows(self, dets, tap_w, lazy=False):
        """amodal_server.detect's rows from decoded detections (the picture made from a tap tap_w wide). lazy: a row that
        would be solved carries `_solve` (fills its pose in place, once) instead; AuxSource decides which to solve."""
        s = tap_w / float(self.pic_w)
        out = []
        for i, d in enumerate(dets):
            uv = np.asarray(d["corners"], float).reshape(8, 2)
            flag = np.asarray(d["flag_prob"], float).reshape(8, 4).argmax(1)
            use = flag != 3
            row = dict(uv8=(uv + 0.5) * s - 0.5, flag=flag.astype(int), score=float(d["score"]), range_m=float("nan"),
                       rel_sigma=float("nan"), accepted=False, idx=i, head=self.name, t=None, R=None, cov_t=None, cov_n_deg=None)
            if use.sum() >= 4 and d["score"] >= self.pnp_min_score:
                sig = np.asarray(d["sigma_px"], float) * self.temperature
                row["_solve"] = self._solver(row, uv, use, sig)
                if not lazy:
                    row["_solve"]()
            out.append(row)
        return out

    def _solver(self, row, uv, use, sig):
        def solve():
            if row.pop("_solve", None) is None:
                return
            r = self.solve(uv, use, sig)
            if r is not None and np.isfinite(r["cov_t"]).all():
                rng = float(np.linalg.norm(r["t"]))
                rel = float(np.sqrt(np.trace(r["cov_t"]) / 3.0)) / rng
                row.update(range_m=rng, rel_sigma=rel, accepted=bool(np.isfinite(rel) and rel <= self.accept_rel_sigma),
                           t=np.asarray(r["t"], float).reshape(3), R=np.asarray(r["R"], float).reshape(3, 3),
                           cov_t=np.asarray(r["cov_t"], float).reshape(3, 3), cov_n_deg=float(r["cov_n_deg"]))
        row["_solve"] = solve          # popped by the first call
        return solve

    def _check_tap(self, w, h):
        """The PnP takes the tap to be the camera's whole frame resized (any width: picture px -> frame px is one scale). A tap
        of another aspect is a crop or a different camera; say so once (the main net and V3 would be off the same way)."""
        self._tap_warned = True
        cw, ch = self.camera.width, self.camera.height
        if abs(w * ch - h * cw) > max(cw, ch):
            import sys
            print("aux_heads: the tap is %d x %d, the camera (%s) %d x %d: not the same frame; the out-of-frame PnP will be off"
                  % (w, h, self.camera.source, cw, ch), file=sys.stderr)

    def detect(self, tap_bgr, lazy=False):
        if not self._tap_warned:
            self._check_tap(tap_bgr.shape[1], tap_bgr.shape[0])
        t0 = time.perf_counter()
        x = self.preprocess(tap_bgr)
        t1 = time.perf_counter()
        out = self.backend.run(x)
        t2 = time.perf_counter()
        dets = self.decode(out)
        t3 = time.perf_counter()
        rows = self.rows(dets, tap_bgr.shape[1], lazy=lazy)
        t4 = time.perf_counter()
        self.last_ms = dict(pre=(t1 - t0) * 1e3, infer=(t2 - t1) * 1e3, decode=(t3 - t2) * 1e3, pnp=(t4 - t3) * 1e3,
                            total=(t4 - t0) * 1e3, n_det=len(dets), n_pnp=0 if lazy else sum(1 for r in rows if r["t"] is not None))
        return rows


HEADS = {AmodalCorners.name: AmodalCorners}


def outer_area(r):
    """gate_net's ordering: the area of the outer square's predicted quad (_quad_area_outer)."""
    q = np.nan_to_num(np.asarray(r["uv8"], float))[4:8]
    return 0.5 * abs(float(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1))))


class Rows(list):
    """The rows of one frame; solve_all() solves every PnP still deferred (gate_net._aux calls it before a pick that needs
    every row, e.g. the v2-chain fallback when the pose publish found nothing)."""
    n_pnp = 0

    def solve_all(self):
        for r in self:
            f = r.get("_solve")
            if f is not None:
                f()
                self.n_pnp += 1


class AuxSource:
    """gate_net's onboard AUX source: callable(img) -> the rows of every head (Rows), in order; idx renumbered over the list.

    first_ok(row) -> bool (gate_net.aux_first_ok: the publish rule's test on one row): the PnPs are solved LAZILY, in gate_net's
    pick order (largest outer quad first, list order on ties), stopping at the first row the rule takes. gate_net's pick is the
    largest row that passes, so it is the same row as with every PnP solved; a pick that needs the rest calls Rows.solve_all().
    first_ok None: every PnP solved (amodal_server's rows exactly)."""
    takes_img = True

    def __init__(self, heads, first_ok=None):
        self.heads = list(heads)
        self.first_ok = first_ok
        self.n_calls = 0
        self.last_ms = 0.0
        self.last_split = {}

    def __call__(self, img):
        t0 = time.perf_counter()
        rows = Rows()
        for h in self.heads:
            rows.extend(h.detect(img, lazy=True))
        for i, r in enumerate(rows):
            r["idx"] = i
        t1 = time.perf_counter()
        self.resolve(rows)
        t2 = time.perf_counter()
        self.n_calls += 1
        self.last_ms = (t2 - t0) * 1e3
        self.last_split = dict(heads=(t1 - t0) * 1e3, pnp=(t2 - t1) * 1e3, n_pnp=rows.n_pnp, n_rows=len(rows))
        return rows

    def resolve(self, rows):
        """Solve the deferred PnPs of `rows` (Rows): in pick order until first_ok passes, or all when there is no first_ok."""
        if self.first_ok is None:
            rows.solve_all()
            return rows
        for r in sorted((r for r in rows if r.get("_solve") is not None), key=outer_area, reverse=True):
            r["_solve"]()
            rows.n_pnp += 1
            if self.first_ok(r):
                break
        return rows

    def describe(self):
        return [h.describe() for h in self.heads]


def build_head(head, backend_kind, model, sha256=None, threads=4, pnp_min_score=0.0, camera=None):
    """One head on its backend. camera: the DroneCamera its geometry is solved with; None = DroneCamera.from_detector(), the
    drone's calibration as gate_detector (the main net, V3) has it in this process. Every head gets the same kind of object."""
    path = resolve(model) if model else None
    if not path:
        raise AuxConfigError("DET_NET_AUX_ONBOARD needs DET_NET_AUX_MODEL (an ONNX for ort, an engine for trt)")
    if not os.path.isfile(path):
        raise AuxConfigError("DET_NET_AUX_MODEL %s: no such file" % path)
    if sha256:
        got = _sha256(path)
        if got != str(sha256).strip().lower():
            raise AuxConfigError("DET_NET_AUX_MODEL %s hashes to %s, DET_NET_AUX_MODEL_SHA256 says %s" % (path, got, sha256))
    if head not in HEADS:
        raise AuxConfigError("DET_NET_AUX_HEAD %r: one of %s" % (head, sorted(HEADS)))
    spec = load_spec(path)
    if camera is None:
        camera = DroneCamera.from_detector()
    be = make_backend(backend_kind, path, threads)
    return HEADS[head](be, spec, pnp_min_score=pnp_min_score, camera=camera)


def build_source(cfg, pnp_min_score, first_ok=None, camera=None):
    """The AuxSource NetConfig's DET_NET_AUX_* name (one head today), every head with the same camera (build_head's)."""
    if camera is None:
        camera = DroneCamera.from_detector()
    return AuxSource([build_head(cfg.aux_head, cfg.aux_backend, cfg.aux_model, cfg.aux_model_sha256, cfg.ort_threads,
                                 pnp_min_score, camera)], first_ok)
