#!/usr/bin/env python3
"""Ground-truth gate corners for simulated frames: the eight corners of every gate, projected
through the drone's real camera at the pose the frame was rendered from, as the corner labels
the learned detector trains on (the archive's tools/learned/label/schema.py LABELS_SCHEMA).

    python3 -s tools/ros2/gt_corners.py --truth flight.npz --fps 30 --scenario quad8 --out DIR
    python3 -s tools/ros2/gt_corners.py --truth RUN/csv/ros_sim_truth.csv --frames RUN/frames --scenario course --out DIR

writes DIR/labels_sim_<scenario>.parquet and DIR/truth.csv.

THE POSE AT A FRAME. The truth is a time series of the drone's pose: tools/quad's flight.npz
(100 Hz: t, x = p v q w W), or /sim/truth (sim_node, 50 Hz) as bag_to_csv.py --all writes it
(ros_sim_truth.csv: t_mono_s, p, v, q). Each frame's render time is interpolated into it: a cubic
Hermite on the position with the velocity as its tangents, slerp on the attitude. The frames' times
come from a directory of recorded frames (image_source_node record_dir:=, f<frame>_sim<ns>_t<ns>.png:
the session stamp `t`, the clock /sim/truth is stamped on; `--clock sim`, Gazebo's), a CSV (frame,
t), or a regular --fps grid over the series.

WHICH TRUTH, in the closed loop. Gazebo's drone is moved from /sim/truth by gz_pose.py (50 Hz,
through a service call), so a picture shows the last pose that LANDED before it was rendered, not
the plant's pose at its stamp. For the labels of a recorded closed-loop flight use Gazebo's own
pose: tools/ros2/gz_pose_log.py's CSV with `--interp hold --clock sim` (exact: the pose of the
simulation step the picture was rendered in). /sim/truth with Hermite is right for a continuous
truth rendered at that very pose (playback that sets the pose before each picture, flight.npz). `--readout-s` > 0 models a rolling shutter: each corner at the time its own
row was exposed, top row at the frame's time (fixed point on the row, three passes); 0, the
default, is the global shutter Gazebo renders.

THE GATES. The map's eleven physical openings (flight_client/course_map_pq1.json, lap 0: gate_id
0-10, 9t and 9b stacked), each a square frame 2.69875 m outside, a 1.4986 m opening, 0.10 m deep
(the sizes gazebo_world.py draws and the map's _README states). Which depth face the real labels
mark is NOT KNOWN; `--face` chooses: `front` (the face the course approaches, -axis), `back`
(+axis), `mid` (the frame's mid-plane), `toward` (the default: the face on the camera's side), or
`silhouette`: the outer square on the near face and the opening on the FAR one, which is the
outline a uniformly coloured frame shows from in front: through the opening the bars' inner
sides are seen, so the opening's visible edge is the far face's (in the toy world at 2.7 m from
gate 1 the near and far inner corners are 17-20 px apart at 1920; the real labels' rule is the
question above).

THE SLOTS. Per gate, inner TL, TR, BR, BL then outer TL, TR, BR, BL (schema KEYPOINT_NAMES), each
square ordered IMAGE-CANONICALLY as flight_client/gate_corners_v2.py's _pick_tl_tr_br_bl does: TL
the smallest u + v, TR the largest u - v, BR the largest u + v, BL the smallest u - v, on the
distorted pixels. A square with a corner that cannot be projected (behind the camera, or outside
the field where the distortion model is monotonic) is ordered the same way on the camera-plane
coordinates (the point's offset along the camera's right and down axes): the visible corners keep
a consistent slot, the others are v 0 anyway.

VISIBILITY. v 0: outside the picture (or not projectable), x = y = NaN, the archive's "absent"
convention. v 1: in the picture but hidden: the segment from the camera's centre to the corner
passes through any of the 11 x 4 box members (every gate's top, bottom, left and right bar,
analytically), or the gate is seen from behind (the camera on its +axis side; `--rear-v 2` labels
those visible). v 2: in the picture and seen. Every gate with a corner in the picture is written,
all eight rows; every frame is complete (`complete` 1 in truth.csv): every gate in view is labelled.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import sim_camera  # noqa: E402

GATE_OUTER_M = 2.69875
GATE_INNER_M = 1.4986
GATE_DEPTH_M = 0.10
MAP_PATH = os.path.join(REPO, "flight_client", "course_map_pq1.json")
FACES = ("toward", "front", "back", "mid", "silhouette")
KEYPOINT_NAMES = ("in_tl", "in_tr", "in_br", "in_bl", "out_tl", "out_tr", "out_br", "out_bl")

# the archive's LABELS_SCHEMA (AIGP-Physical-Qualifier tools/learned/label/schema.py), column for column
LABELS_COLUMNS = [
    ("session_id", "string", False), ("drone", "string", False), ("calib_sha1", "string", False),
    ("split", "string", False), ("frame_id", "int32", False), ("gate_id", "int32", False),
    ("kpt_idx", "int8", False), ("x", "float64", False), ("y", "float64", False), ("v", "int8", False),
    ("conf", "float32", False), ("source", "string", False), ("derive_mode", "string", True),
    ("verified", "string", False), ("range_m_inner", "float32", True), ("range_m_outer", "float32", True),
    ("max_reproj_inner_px", "float32", True), ("max_reproj_outer_px", "float32", True),
    ("reject_reason", "string", True)]


def _pyarrow():
    """pyarrow, from the user site when `python3 -s` hides it (it is only for the writing)."""
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        import site
        sys.path.append(site.getusersitepackages())
    import pyarrow
    return pyarrow


def labels_schema():
    pa = _pyarrow()
    t = {"string": pa.string(), "int32": pa.int32(), "int8": pa.int8(), "float64": pa.float64(), "float32": pa.float32()}
    return pa.schema([pa.field(n, t[k], nullable=null) for n, k, null in LABELS_COLUMNS])


# ---- the gates ------------------------------------------------------------------------------

def load_gates(path=MAP_PATH):
    """The 11 physical openings (map_fusion.load_map's rule: lap 0): gate_id, label, p NED,
    axis (unit, the direction of travel)."""
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    out = []
    for g in m["gates"]:
        if g["lap"] != 0:
            continue
        a = np.asarray(g["through_axis_ned"], float)
        out.append(dict(gate_id=int(g["gate_id"]), label=str(g["lap_gate"]), p=np.asarray(g["opening_centre_ned"], float),
                        axis=a / np.linalg.norm(a)))
    return out


def gate_axes(g):
    """(a, h, u): the through-axis, the horizontal in the gate's plane (a turned 90 deg to the
    right, seen from above: the right as the course approaches), and up (NED -z)."""
    a = g["axis"]
    u = np.array([0.0, 0.0, -1.0])
    h = np.cross(-u, a)                    # down x forward = right in NED
    h = h / np.linalg.norm(h)
    return a, h, u


def corners_world(g, face_offset, outer_offset=None):
    """(8, 3): the inner square then the outer, each in the world order +h+u, -h+u, -h-u, +h-u
    (the order is re-made image-canonically after projection), on the plane `face_offset` m
    along the axis from the opening's centre (the outer square on `outer_offset`'s, if given)."""
    a, h, u = gate_axes(g)
    out = []
    for half, off in ((GATE_INNER_M / 2.0, face_offset), (GATE_OUTER_M / 2.0, face_offset if outer_offset is None else outer_offset)):
        c = g["p"] + off * a
        for sh, su in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            out.append(c + sh * half * h + su * half * u)
    return np.array(out)


def boxes(gates):
    """Every bar of every gate as an oriented box: (centres (M, 3), axes (M, 3, 3) rows a h u,
    half sizes (M, 3), gate index (M,))."""
    w = (GATE_OUTER_M - GATE_INNER_M) / 2.0
    off = GATE_INNER_M / 2.0 + w / 2.0
    C, A, Hs, gi = [], [], [], []
    for i, g in enumerate(gates):
        a, h, u = gate_axes(g)
        R = np.array([a, h, u])
        for dc, half in ((off * u, (GATE_DEPTH_M / 2, GATE_OUTER_M / 2, w / 2)), (-off * u, (GATE_DEPTH_M / 2, GATE_OUTER_M / 2, w / 2)),
                         (off * h, (GATE_DEPTH_M / 2, w / 2, GATE_INNER_M / 2)), (-off * h, (GATE_DEPTH_M / 2, w / 2, GATE_INNER_M / 2))):
            C.append(g["p"] + dc)
            A.append(R)
            Hs.append(half)
            gi.append(i)
    return np.array(C), np.array(A), np.array(Hs), np.array(gi)


def segment_blocked(c0, P, bx, end_eps=1e-3):
    """(N,) bool: the segment from c0 to each P (N, 3), stopped `end_eps` m short of P, passes
    through the inside of any box (the slab test, strict: grazing a face does not block)."""
    C, A, Hs, _ = bx
    d = P - c0                                            # (N, 3)
    L = np.linalg.norm(d, axis=1)
    t_end = np.clip(1.0 - end_eps / np.maximum(L, 1e-9), 0.0, 1.0)
    o = np.einsum("mij,mj->mi", A, c0[None, :] - C)       # (M, 3): the camera in each box's frame
    dd = np.einsum("mij,nj->nmi", A, d)                   # (N, M, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-Hs[None] - o[None]) / dd
        t2 = (Hs[None] - o[None]) / dd
    lo = np.where(np.abs(dd) < 1e-15, np.where(np.abs(o[None]) < Hs[None], -np.inf, np.inf), np.minimum(t1, t2))
    hi = np.where(np.abs(dd) < 1e-15, np.where(np.abs(o[None]) < Hs[None], np.inf, -np.inf), np.maximum(t1, t2))
    tin = lo.max(axis=2)
    tout = hi.min(axis=2)
    hit = (tin < tout) & (tout > 0.0) & (tin < t_end[:, None])
    return hit.any(axis=1)


def pick_tl_tr_br_bl(p):
    """gate_corners_v2._pick_tl_tr_br_bl's rule as indices into p (4, 2), or None on a tie."""
    s = p[:, 0] + p[:, 1]
    d = p[:, 0] - p[:, 1]
    idx = (int(np.argmin(s)), int(np.argmax(d)), int(np.argmax(s)), int(np.argmin(d)))
    return idx if len(set(idx)) == 4 else None


# ---- one frame ------------------------------------------------------------------------------

class Labeller:
    def __init__(self, cam, gates=None, face="toward", rear_v=1, readout_s=0.0, prefilter_px=0.0):
        """`prefilter_px` > 0 (default off, the labels are unchanged): with a rolling shutter, a gate none of whose corners
        lies within that many pixels of the picture when projected at the frame's time is skipped before the per-row
        iteration (which costs a pose evaluation per corner); the row shift is bounded by the rotation over the readout, so
        a margin of a few hundred pixels never drops a gate the full computation would have kept."""
        if face not in FACES:
            raise ValueError(f"face is one of {FACES}, not {face!r}")
        self.cam, self.face, self.rear_v, self.readout = cam, face, int(rear_v), float(readout_s)
        self.prefilter_px = float(prefilter_px)
        self.gates = gates if gates is not None else load_gates()
        self.bx = boxes(self.gates)

    def _offset(self, g, c0):
        """(inner square's, outer square's) offset along the axis."""
        toward = GATE_DEPTH_M / 2 if float(np.dot(c0 - g["p"], g["axis"])) > 0 else -GATE_DEPTH_M / 2
        return {"front": (-GATE_DEPTH_M / 2,) * 2, "back": (GATE_DEPTH_M / 2,) * 2, "mid": (0.0, 0.0),
                "toward": (toward, toward), "silhouette": (-toward, toward)}[self.face]

    def frame(self, pose_at, t):
        """Every gate with a corner in the picture at time t: a list of dicts (gate_id, uv (8, 2)
        in slot order, v (8,), range_inner, range_outer, rear). `pose_at(t)` -> (p, R_wb)."""
        cam = self.cam
        p, R = pose_at(t)
        c0 = cam.centre(p, R)
        out = []
        for g in self.gates:
            X = corners_world(g, *self._offset(g, c0))
            uv, ok, _z = cam.project(X, p, R)
            if self.readout > 0 and self.prefilter_px > 0:
                m = self.prefilter_px
                near = ok & (uv[:, 0] >= -m) & (uv[:, 0] <= cam.width + m) & (uv[:, 1] >= -m) & (uv[:, 1] <= cam.height + m)
                if not near.any():
                    continue
            if self.readout > 0:
                # a rolling shutter: each corner at its own row's time (the top row at t)
                for _ in range(3):
                    rows = np.where(ok, uv[:, 1], 0.0)
                    tk = t + np.clip(rows / cam.height, 0.0, 1.0) * self.readout
                    for k in range(8):
                        pk, Rk = pose_at(float(tk[k]))
                        uv[k:k + 1], ok[k:k + 1], _ = cam.project(X[k:k + 1], pk, Rk)
            inimg = ok & cam.in_image(uv)
            if not inimg.any():
                continue
            blocked = segment_blocked(c0, X, self.bx)
            rear = float(np.dot(c0 - g["p"], g["axis"])) > 0
            v = np.where(inimg, np.where(blocked | (rear and self.rear_v == 1), 1, 2), 0).astype(np.int8)
            # the slots: each square image-canonical
            order = []
            Rc = cam.R_world_cv(R)
            for sq in (slice(0, 4), slice(4, 8)):
                idx = pick_tl_tr_br_bl(uv[sq]) if ok[sq].all() else None
                if idx is None:                               # the camera-plane coordinates instead
                    q = (X[sq] - c0) @ Rc[:, :2]
                    idx = pick_tl_tr_br_bl(q)
                if idx is None:
                    idx = (0, 1, 2, 3)
                order += [sq.start + i for i in idx]
            uv, v = uv[order], v[order]
            uv[v == 0] = np.nan
            out.append(dict(gate_id=g["gate_id"], label=g["label"], uv=uv, v=v, rear=rear,
                            range_inner=float(np.linalg.norm(X[:4].mean(axis=0) - c0)),
                            range_outer=float(np.linalg.norm(X[4:].mean(axis=0) - c0)),
                            xyz=X[order]))             # the corners in the world, slot order (z-buffer visibility)
        return out


# ---- the truth series -----------------------------------------------------------------------

class Trajectory:
    """A pose series: t (N,), p (N, 3), v (N, 3), q (N, 4) body to NED, w first. `hold`: the
    pose is piecewise constant (Gazebo's own, gz_pose_log.py): at t, the last sample at or before
    it, not an interpolation."""

    def __init__(self, t, p, v, q, hold=False):
        self.hold = bool(hold)
        o = np.argsort(t)
        self.t, self.p, self.v = np.asarray(t, float)[o], np.asarray(p, float)[o], np.asarray(v, float)[o]
        q = np.asarray(q, float)[o]
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        for k in range(1, len(q)):                           # one hemisphere, so slerp takes the short way
            if np.dot(q[k], q[k - 1]) < 0:
                q[k] = -q[k]
        self.q = q

    @classmethod
    def load(cls, path, hold=False):
        if path.endswith(".npz"):
            F = np.load(path, allow_pickle=True)
            X = F["x"]
            return cls(F["t"], X[:, 0:3], X[:, 3:6], X[:, 6:10], hold)
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if "p" in rows[0]:                                  # bag_to_csv --all: ros_sim_truth.csv
            arr = lambda r, k: [float(x) for x in r[k].split()]  # noqa: E731
            return cls([float(r["t_mono_s"]) for r in rows], [arr(r, "p") for r in rows], [arr(r, "v") for r in rows],
                       [arr(r, "q") for r in rows], hold)
        col = lambda *ks: np.array([[float(r[k]) for k in ks] for r in rows])  # noqa: E731
        return cls(col("t")[:, 0], col("pn", "pe", "pd"), col("vn", "ve", "vd"), col("qw", "qx", "qy", "qz"), hold)

    def __call__(self, t):
        """(p, R_wb) at t: Hermite on p with v, slerp on q (or the held sample). Outside the
        series: the end pose."""
        T = self.t
        if self.hold:
            k = max(int(np.searchsorted(T, t + 1e-6, side="right")) - 1, 0)
            return self.p[k].copy(), sim_camera.quat_to_rot(self.q[k])
        if t <= T[0]:
            return self.p[0].copy(), sim_camera.quat_to_rot(self.q[0])
        if t >= T[-1]:
            return self.p[-1].copy(), sim_camera.quat_to_rot(self.q[-1])
        k = int(np.searchsorted(T, t, side="right")) - 1
        h = T[k + 1] - T[k]
        s = (t - T[k]) / h
        h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
        p = h00 * self.p[k] + h10 * h * self.v[k] + h01 * self.p[k + 1] + h11 * h * self.v[k + 1]
        return p, sim_camera.quat_to_rot(slerp(self.q[k], self.q[k + 1], s))

    def quat(self, t):
        T = self.t
        if self.hold:
            return self.q[max(int(np.searchsorted(T, t + 1e-6, side="right")) - 1, 0)]
        if t <= T[0]:
            return self.q[0]
        if t >= T[-1]:
            return self.q[-1]
        k = int(np.searchsorted(T, t, side="right")) - 1
        return slerp(self.q[k], self.q[k + 1], (t - T[k]) / (T[k + 1] - T[k]))


def slerp(q0, q1, s):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 1.0 - 1e-12:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)


FRAME_RE = re.compile(r"f(\d+)_sim(-?\d+)_t(-?\d+)\.png$")


def frame_times(frames=None, times_csv=None, fps=None, traj=None, clock="t"):
    """[(frame_id, t)]: from recorded frames (`clock` t: the session stamp, sim: Gazebo's), a CSV
    (frame, t), or a regular grid at `fps` over the trajectory."""
    if frames:
        out = []
        for path in sorted(glob.glob(os.path.join(frames, "f*_sim*_t*.png"))):
            m = FRAME_RE.search(os.path.basename(path))
            if m:
                out.append((int(m.group(1)), int(m.group(3 if clock == "t" else 2)) * 1e-9))
        return out
    if times_csv:
        with open(times_csv, newline="", encoding="utf-8") as f:
            return [(int(r["frame"]), float(r["t"])) for r in csv.DictReader(f)]
    n = int(math.floor((traj.t[-1] - traj.t[0]) * fps)) + 1
    return [(k, traj.t[0] + k / fps) for k in range(n)]


# ---- the outputs ----------------------------------------------------------------------------

def calib_sha1(path):
    with open(path, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()[:12]


def label_rows(frame_id, gates_out, session_id, drone, sha, split):
    rows = []
    for g in gates_out:
        for k in range(8):
            rows.append(dict(session_id=session_id, drone=drone, calib_sha1=sha, split=split, frame_id=int(frame_id),
                             gate_id=int(g["gate_id"]), kpt_idx=k, x=float(g["uv"][k, 0]), y=float(g["uv"][k, 1]),
                             v=int(g["v"][k]), conf=1.0, source="sim", derive_mode=None, verified="sim",
                             range_m_inner=g["range_inner"], range_m_outer=g["range_outer"],
                             max_reproj_inner_px=None, max_reproj_outer_px=None, reject_reason=None))
    return rows


def write_parquet(rows, path):
    pa = _pyarrow()
    import pyarrow.parquet as pq
    schema = labels_schema()
    cols = {f.name: [r[f.name] for r in rows] for f in schema}
    pq.write_table(pa.table(cols, schema=schema), path)


def run(a):
    cam = sim_camera.Camera.for_drone(a.drone) if not a.calibration else sim_camera.Camera.from_calibration(a.calibration)
    calib = a.calibration or os.path.join(REPO, "calibration", a.drone, "camera_intrinsics.json")
    traj = Trajectory.load(a.truth, hold=a.interp == "hold")
    lab = Labeller(cam, load_gates(a.map), face=a.face, rear_v=a.rear_v, readout_s=a.readout_s)
    times = frame_times(a.frames, a.times, a.fps, traj, a.clock)
    os.makedirs(a.out, exist_ok=True)
    session_id = a.session_id or f"sim_{a.scenario}"
    sha = calib_sha1(calib)
    rows = []
    with open(os.path.join(a.out, "truth.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_id", "t", "pn", "pe", "pd", "qw", "qx", "qy", "qz", "cam_n", "cam_e", "cam_d",
                    "n_gates", "n_v2", "n_v1", "complete"])
        for fid, t in times:
            p, R = traj(t)
            q = traj.quat(t)
            c = cam.centre(p, R)
            gl = lab.frame(traj, t)
            vs = np.concatenate([g["v"] for g in gl]) if gl else np.zeros(0)
            w.writerow([fid, f"{t:.9f}", *(f"{x:.6f}" for x in p), *(f"{x:.9f}" for x in q), *(f"{x:.6f}" for x in c),
                        len(gl), int((vs == 2).sum()), int((vs == 1).sum()), 1])
            rows += label_rows(fid, gl, session_id, a.drone, sha, a.split)
    path = os.path.join(a.out, f"labels_sim_{a.scenario}.parquet")
    write_parquet(rows, path)
    print(f"gt_corners: {len(times)} frames, {len(rows) // 8} gate labels -> {path}, {a.out}/truth.csv")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", required=True, help="flight.npz (tools/quad) or ros_sim_truth.csv (bag_to_csv --all) or t,pn..qz CSV")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--frames", help="recorded frames (image_source_node record_dir:=)")
    g.add_argument("--times", help="CSV of frame, t")
    g.add_argument("--fps", type=float, help="a regular grid of frame times over the truth")
    ap.add_argument("--clock", choices=("t", "sim"), default="t", help="--frames: which stamp in the name the truth is on")
    ap.add_argument("--interp", choices=("hermite", "hold"), default="hermite",
                    help="hermite: a continuous truth (/sim/truth, flight.npz); hold: Gazebo's piecewise-constant pose (gz_pose_log.py)")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drone", default="gollum")
    ap.add_argument("--calibration", default=None, help="a camera_intrinsics.json (default: the drone's)")
    ap.add_argument("--map", default=MAP_PATH)
    ap.add_argument("--face", choices=FACES, default="toward")
    ap.add_argument("--rear-v", type=int, choices=(1, 2), default=1, help="v of an in-picture corner of a gate seen from behind")
    ap.add_argument("--readout-s", type=float, default=0.0, help="rolling-shutter readout, top to bottom (0: global)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--session-id", default=None, help="the labels' session_id (default sim_<scenario>)")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
