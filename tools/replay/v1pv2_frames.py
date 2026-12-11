#!/usr/bin/env python3
"""The flown V1pV2 detector, per frame of a recorded run's camera.mkv: every candidate it made.

    python3 tools/replay/v1pv2_frames.py gollum/0185_auto --out DIR                  every decoded frame
    python3 tools/replay/v1pv2_frames.py gollum/0185_auto --out DIR --mode schedule \\
        --frames-fed REPLAY.frames_fed.csv                                          only what the replay fed
    ... --replay-dir REPLAY_OUT        join each published sighting to the replay's map fusion (mapgate)
    ... --video V.mkv | --frames-dir DIR    a materialised variant's pixels, the run's stamps and calibration
    ... --summary                           print the counts (also: v1pv2_frames.py summary OUT/RUN.parquet)
    ... --frames-dir VARIANT --rs-hints variant --param DET_RS_CORRECT=1
                                            the rolling-shutter correction with each variant frame's own
                                            motion (variant_hints: the generator's omega / v x k)

The detector is built exactly as the vision worker builds it on a course run
(onboard/vision_proc.worker) and as flight_client/test_frame_driver_native.py:run() does: the
960 px tap (DET_CALIB_FRAME_W), the run's drone and calibration, `seqlib.args.parse_args
--drone D --profile course_0185 --camera off --native both --native-cuda allow`, the three wall-clock
budgets at 0 (tools/replay/run.py BUDGETS_OFF: with them on the output depends on this machine's
speed), `gate_hold.GateMeasurement(...)._detector()`, `_frame_native = True` (--native-det on),
and `detector_mode()` asserted to be V1pV2. No flight code is changed: one instance method of the
detector is wrapped to keep the classical stage's own list (`first`), which the frame otherwise
drops after the merge.

The video is decoded IN ORDER, never seeked (cv2.CAP_PROP_POS_FRAMES is not used: D-45), and each
frame scaled to 960x540 with cv2.INTER_LINEAR as tools/replay/harness.Video does. Per frame:
`det.observe_all([d for d in det.detect(img) if d.label == GATE_LABEL], img_bgr=img)`.

Output, one row per candidate per frame, `<out>/<run>.parquet`:

  * the published list (observe_all's return) -- each published object is one of the two lists
    below, so `published` / `out_rank` mark it there;
  * the classical stage's list (`src` classical, or partial for `hsv+partial`), published or not,
    with `corners4` (its 4x2 `corners_px`, in 1920 px) and `slot_set` (inner for a method with
    `+inner-solvepnp`, outer for `+solvepnp`, '' otherwise);
  * `det._v2_frame_all` (`src` v2): EVERY v2 candidate including the rejected, with its
    GateCorners (`_v2_gc`): uv8 / vis8 / src8 / pose / pose_trusted / reasons / demoted.

`<out>/<run>.frames.parquet` has one row per frame processed (candidate counts, the localize
filter's frame count), so a frame with no candidate is still on record. `<out>/<run>.json` is the
sidecar: the PQ2 commit, the params export's sha256, every native module's build hash, the
calibration's sha1, the cv2/numpy versions, the mode, frames decoded and frames fed.

Coordinates: az_deg / el_deg are the body-frame bearing of `pos_body_xyz` computed as
start_sequence's mapgate does (degrees(atan2(y, x)), degrees(atan2(z, x))) but BEFORE the pad's
camera-pitch retilt; px/py/pz carry the position so the retilt can be applied later
(map_fusion.retilt_sighting). The map join below applies the replay's own pad pitch.

Map fusion (--replay-dir, the output directory of `run.py one replay CASE --out DIR` or `run.py
check CASE --keep DIR`): `mapgate.csv.gz` there is joined to every published sighting by t_cap
and the sighting's identity -- (method, range_m, az_deg, el_deg, reproj_px, nx, ny, nz) as repr
text after map_fusion.retilt_sighting with the replay's measured pad pitch (its run's meta.json
`camera_pitch.delta_deg`). Columns map_status (mapgate `status`: matched / bearing / ambiguous /
duplicate / no_match / normal_tilted / stale), map_gate (the map label, "9b" included; "" when none), map_accepted, nis, nis_f,
sig_h, map_join (exact / approx / none). A frame the replay never fed is `not_fed`; a fed frame
the fusion never logged (before the pad pitch was known, the map-init frame) is `not_offered`.
In `--mode every` the localize filter has seen more frames than in the replay, so a fed frame's
sightings may differ in the last bits: those join `approx` (same method, |d az|, |d el| < 0.05 deg,
|d range| < 1 %), else `none` with map_status `unmatched`.

Run under WSL / the board with the system python3 (numpy 1.21.5, OpenCV 4.5.4) and the native
modules built (native/build.sh); pyarrow is taken from the user site when -s
hides it (it is imported only to write, after every number is computed).
"""
import argparse
import bisect
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in ("onboard/msp", "onboard", "flight_client", "tools/replay", "tools"):
    _q = os.path.join(REPO, _p)
    if _q not in sys.path:
        sys.path.insert(0, _q)

TAP_W, TAP_H = 960, 540
BUDGETS_OFF = {"VIS_OBSERVE_BUDGET_MS": 0.0, "DET_V2_BUDGET_MS": 0.0, "DET_V2_OBSERVE_BUDGET_MS": 0.0}

# Which calibration a run flew (gollum before/after its 2026-09-21 recalibration, keyed by run
# number): tools/replay/log_calibration.py, shared with the torch tools (tools/amodal_corners/camera.for_log).
from log_calibration import ARCHIVE_CALIB, calibration_for, run_number  # noqa: E402,F401


def to_1920(u):
    """A 960 px tap coordinate -> the 1920 px frame it was resized from.

    cv2.resize INTER_LINEAR maps destination pixel centres onto the source as
    x_src = (x_dst + 0.5) / s - 0.5 with s = 960 / 1920, i.e. x_src = 2 x_dst + 0.5: the image
    content at tap pixel u is at 2u + 0.5 in the camera's frame. camera_model.py scales the
    intrinsics by the same s with no half-pixel term (FX * _s, CX * _s), so the detector's own
    model reads a tap pixel u as the full-frame 2u; the label belongs where the pixel content is,
    hence u1920 = 2 u960 + 0.5 (NaN stays NaN)."""
    return 2.0 * u + 0.5


def slot_set(method):
    """Which square a classical fit's corners_px are: '+inner-solvepnp' the opening, '+solvepnp'
    the outer border, '' for every other method (no quad, or a construction)."""
    m = str(method or "")
    if "+inner-solvepnp" in m:
        return "inner"
    if "+solvepnp" in m:
        return "outer"
    return ""


def src_of(method, from_v2):
    if from_v2:
        return "v2"
    return "partial" if str(method or "").endswith("+partial") else "classical"


def resolve_run(arg, flightlogs=None):
    if os.path.isdir(arg):
        return os.path.abspath(arg)
    import localcfg
    return os.path.join(os.path.expanduser(localcfg.flightlogs(flightlogs)), arg)


def read_meta(run_dir):
    p = os.path.join(run_dir, "meta.json")
    if os.path.exists(p) and os.path.getsize(p) > 0:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return None


def camera_stamps(aigplog):
    """camera frame number -> its camera_frame record's t (timestamp_ns / 1e9, exactly as
    harness.read_inputs computes it)."""
    from topic_log import iter_records
    out = {}
    for r in iter_records(aigplog, on_truncated="stop"):
        if r.get("type") == "data" and r["topic"] == "camera_frame":
            v = dict(zip(r["fields"], r["values"]))
            out[int(v["frame"])] = r["timestamp_ns"] / 1e9
    return out


class FcAttitude:
    """The run's FC attitude at a capture time, as the board's gate source hands it to the detector
    worker (onboard/start_sequence.py StartSequence.attitude_at): the fc_attitude records' roll and
    pitch interpolated linearly in time (the first before them, the newest past them), Betaflight's
    roll right + and pitch nose-DOWN + turned to FRD radians (roll, -pitch). Roll and pitch only:
    the levelled upright test reads no yaw."""

    def __init__(self, t, roll_deg, pitch_deg):
        import numpy as np
        o = np.argsort(np.asarray(t, float), kind="stable")
        self.t = np.asarray(t, float)[o]
        self.roll = np.asarray(roll_deg, float)[o]
        self.pitch = np.asarray(pitch_deg, float)[o]
        if len(self.t) < 2:
            raise SystemExit("--gate-upright level: the run's flight.aigplog has fewer than two fc_attitude records")

    @classmethod
    def from_log(cls, aigplog):
        from topic_log import iter_records
        t, r, p = [], [], []
        for rec in iter_records(aigplog, on_truncated="stop"):
            if rec.get("type") == "data" and rec["topic"] == "fc_attitude":
                v = dict(zip(rec["fields"], rec["values"]))
                t.append(rec["timestamp_ns"] / 1e9)
                r.append(float(v["roll_deg"]))
                p.append(float(v["pitch_deg"]))
        return cls(t, r, p)

    def __call__(self, t_cap):
        import numpy as np
        roll = float(np.interp(t_cap, self.t, self.roll))
        pitch = float(np.interp(t_cap, self.t, self.pitch))
        return math.radians(roll), -math.radians(pitch)


def ingest_index_path(session_id):
    """tools/learned's ingest timeline for a session: <repo>/tools/learned/data/frames_index_<id>.parquet."""
    return os.path.join(REPO, "tools", "learned", "data", "frames_index_%s.parquet" % session_id)


def ingest_timeline(path):
    """{file frame k: t_s} from tools/learned ingest's frames_index parquet (ingest/camera_stamps.py:
    file frame k is stamped by its PTS in the container, then snapped to its camera_frame record;
    None where it has none). THE timeline for file frames: counting from meta.json video.first_frame
    put t_cap_s whole seconds off on 0012, 0016, 0019, 0089, 0092, 0094, 0095, 0098, 0108, 0110 and
    0112 (0112: 196 frames, -6.51 s; the board's own mapgate.csv joins at that shift and not at 0),
    because the file lost frames up to an IDR that the count does not know about. On the other
    sessions the two agree bit for bit (t_cap_s = t_s + cam_dt exactly: 0111, 0180, 0185)."""
    pa = _pyarrow()
    t = pa.parquet.read_table(path, columns=["frame_id", "t_s"]).to_pydict()
    return {int(k): (None if v is None or v != v else float(v)) for k, v in zip(t["frame_id"], t["t_s"])}


def camera_frame_of(stamps):
    """The inverse of camera_stamps() (t -> camera frame) and its sorted keys, for a nearest lookup."""
    import numpy as np
    inv = {t: cf for cf, t in stamps.items()}
    return inv, np.array(sorted(inv))


def _cf_for(t, inv, ts, tol=0.004):
    import numpy as np
    cf = inv.get(t)
    if cf is not None or not len(ts):
        return cf
    i = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1))
    j = i - 1 if abs(ts[i - 1] - t) < abs(ts[i] - t) else i
    return inv[ts[j]] if abs(ts[j] - t) < tol else None


def read_frames_fed(path):
    """[(t_cap text, camera frame)] in the order the replay fed them (run.py --frames-fed)."""
    out = []
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        hdr = fh.readline().strip().split(",")
        if hdr != ["t_cap", "camera_frame"]:
            raise SystemExit(f"{path}: not a frames-fed file (header {hdr})")
        for line in fh:
            t, f = line.strip().split(",")
            out.append((t, int(f)))
    return out


def cell(v):
    """The text tools/replay/golden.py writes for a value (floats as repr)."""
    import golden
    return str(golden._cell(v))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ the detector --------
def build_detector(drone, calib=None, mode="V1pV2", gate_upright="body", seq_args=()):
    """(gate_detector module, the flown GateDetector, the parsed args). One per process: the
    calibration and every parameter bind at the first import. `gate_upright` is start_sequence's
    --gate-upright (it derives DET_GATE_UPRIGHT, so a --param of that name would be overridden). `seq_args`: more
    start_sequence options after those (the racing camera's --hover-alt, which the blind-start check reads)."""
    import params
    over = {"DET_CALIB_FRAME_W": float(TAP_W)}
    if calib:
        over["DET_CALIB_JSON"] = calib
    params.override(over, "v1pv2_frames: the 960 px tap and the run's calibration")
    from seqlib.args import parse_args
    a = parse_args(["--drone", drone, "--profile", "course_0185", "--camera", "off", "--native", "both",
                    "--native-cuda", "allow", "--gate-detector", mode, "--gate-upright", gate_upright] + list(seq_args))
    params.override(BUDGETS_OFF, "v1pv2_frames: the detector's wall-clock budgets off")
    import gate_hold
    from seqlib.geometry import gate_range_window
    r_min, r_max = gate_range_window(a)
    meas = gate_hold.GateMeasurement(a.gate_range_m, min_area_px=a.gate_min_area_px,
                                     range_min_m=r_min, range_max_m=r_max)
    gd, det = meas._detector()
    det._frame_native = True                 # --native-det on: what the worker flies
    import detector_presets                  # --gate-detector V3: the base mode V1pV2 plus the preset's params
    if gd.detector_mode() != detector_presets.base_mode(mode):
        raise SystemExit(f"detector mode {gd.detector_mode()!r}, not {detector_presets.base_mode(mode)} ({mode})")
    # keep the classical stage's list: _frame_v1pv2 returns (first, out) and only `out` survives
    # the merge; wrapping the bound method changes nothing it computes
    holder = {"first": None}
    orig = det._frame_v1pv2

    def frame_v1pv2(img_bgr, **kw):          # kw: --gate-upright's `upright`, when it is not the flown body
        first, out = orig(img_bgr, **kw)
        holder["first"] = first
        return first, out
    det._frame_v1pv2 = frame_v1pv2
    det._adapter_holder = holder
    return gd, det, a


def frame_rows(gd, det, img, motion=None, upright=None):
    """One frame: (published list, the classical stage's list, v2's whole list). `motion`: the
    frame's rolling_shutter.MotionHint (DET_RS_CORRECT), applied as the vision worker applies it.
    `upright`: the frame's gate_upright.Upright (--gate-upright level), passed to detect() and
    observe_all() exactly as onboard/vision_proc.py's item_for does; None: the flown calls."""
    holder = det._adapter_holder
    holder["first"] = None
    det._v2_frame_all = []
    if upright is None:
        dets = [d for d in det.detect(img) if d.label == gd.GATE_LABEL]
        pub = det.observe_all(dets, img_bgr=img)
    else:
        dets = [d for d in det.detect(img, upright=upright) if d.label == gd.GATE_LABEL]
        pub = det.observe_all(dets, img_bgr=img, upright=upright)
    if motion is not None:
        pub = det.rs_correct(pub, motion, img.shape)
    first = holder["first"] if holder["first"] is not None else []
    return pub, list(first), list(getattr(det, "_v2_frame_all", []) or [])


def _f(x):
    return float("nan") if x is None else float(x)


def variant_hints(frames_dir, min_cf=0):
    """{camera frame: rolling_shutter.MotionHint} for a racing-speed variant (augment/blur.py's
    frames.jsonl): the motion the GENERATOR moved that frame's rows with -- the recorded flight's
    camera rate and velocity at the frame's t_cap (session_io.omega_cam / v_cam: the logged gyro less
    the ESKF's bias, the ESKF's velocity), x the variant's speed k -- turned back into the body frame
    with the generator's own mount tilt (variant.json camera.tilt_deg). The generator's velocity is
    the CG's (no lever-arm term), so it is the body velocity as the flight's hint carries it.
    Frames at or below `min_cf` get none (the pad, read from the recording at 1x by run_pad.py)."""
    import numpy as np
    import rolling_shutter as rsm
    with open(os.path.join(frames_dir, "variant.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    k = float(meta["k"])
    t = math.radians(float(meta["camera"]["tilt_deg"]))
    ct, st = math.cos(t), math.sin(t)

    def to_body(c):           # inverse of rolling_shutter.body_to_cv
        my, mz, mx = (float(x) for x in c)
        return (ct * mx + st * mz, my, -st * mx + ct * mz)

    out = {}
    with open(os.path.join(frames_dir, "frames.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            cf = int(r["camera_frame"])
            ap = r.get("applied") or {}
            if cf <= min_cf or "omega_cam_rad_s" not in ap:
                continue
            w = np.asarray(ap["omega_cam_rad_s"], float) * k
            v = np.asarray(ap.get("v_cam_m_s", (0.0, 0.0, 0.0)), float) * k
            out[cf] = rsm.MotionHint(float("nan"), to_body(w), to_body(v), "variant x%g" % k)
    return out


def file_hints(path, min_cf=0):
    """{camera frame: rolling_shutter.MotionHint} from a hints file (gsc-rsfix rs_hints.py: the board's own MotionHintSource rebuilt
    from the log, one JSON line per frame with `camera_frame` and `hint` = MotionHint.as_tuple()); frames without one get none."""
    import rolling_shutter as rsm
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            cf = r.get("camera_frame")
            if not r.get("ok") or cf is None or int(cf) <= min_cf:
                continue
            out[int(cf)] = rsm.MotionHint.from_tuple(r["hint"])
    return out


def cov_columns(unc, o):
    """The measured covariance of a ranged candidate (pose_uncertainty), as map_fusion.COV_COLUMNS: nan where there is none.
    Reasons "ok" (corner noise through the PnP Jacobian) and "external" (a pose estimated elsewhere, passed through with its own
    covariance: the amodal fallback's pose fixes, the gate-9 stack stage) both count, as in map_fusion.Sighting.from_observation;
    "external" was dropped here until 2026-10-24, so a replay's fallback fixes fused with the fixed model."""
    import numpy as np
    out = dict.fromkeys(("cov_xx", "cov_xy", "cov_xz", "cov_yy", "cov_yz", "cov_zz", "cov_normal_sigma"), math.nan)
    pc = unc.for_observation(o) if unc is not None else None
    if pc is not None and pc.reason in ("ok", "external") and bool(np.all(np.isfinite(pc.pos_cov_body))):
        C = pc.pos_cov_body
        out.update(cov_xx=float(C[0, 0]), cov_xy=float(C[0, 1]), cov_xz=float(C[0, 2]), cov_yy=float(C[1, 1]),
                   cov_yz=float(C[1, 2]), cov_zz=float(C[2, 2]), cov_normal_sigma=float(pc.normal_sigma))
    elif unc is not None and getattr(o, "range_trusted", False) and getattr(o, "external_pose_cov", None) is not None:
        # a ranged fix with its OWN covariance but no normal (the amodal fallback's position fix under DET_NET_AUX_PUBLISH_NORMAL
        # false, the default since 2026-10-24): for_observation refuses a normal-less fix, so its covariance was dropped here
        # (det-closemodes, --gate-map-row-cov reads it). The position covariance only; no normal sigma.
        C = np.asarray(o.external_pose_cov[0], float).reshape(3, 3)
        if bool(np.all(np.isfinite(C))):
            C = 0.5 * (C + C.T)
            out.update(cov_xx=float(C[0, 0]), cov_xy=float(C[0, 1]), cov_xz=float(C[0, 2]), cov_yy=float(C[1, 1]),
                       cov_yz=float(C[1, 2]), cov_zz=float(C[2, 2]))
    return out


def obs_row(gd, o, from_v2, unc=None):
    """Every column of one candidate (no frame ids). `unc`: a pose_uncertainty.PoseUncertainty adds the cov_* columns."""
    import numpy as np
    pos = o.pos_body_xyz
    px, py, pz = (float(pos[0]), float(pos[1]), float(pos[2])) if pos is not None else (math.nan,) * 3
    n = o.normal_body_xyz
    nx, ny, nz = (float(n[0]), float(n[1]), float(n[2])) if n is not None else (math.nan,) * 3
    bb = o.bbox_used if o.bbox_used is not None else (math.nan,) * 4
    c = o.center_px if o.center_px is not None else (math.nan, math.nan)
    r = dict(
        method=str(o.method), range_m=_f(o.range_m),
        az_deg=math.degrees(math.atan2(py, px)), el_deg=math.degrees(math.atan2(pz, px)),
        px=px, py=py, pz=pz, nx=nx, ny=ny, nz=nz,
        reproj_px=_f(o.reproj_error_px), area_px=_f(o.area_px),
        x1=float(bb[0]), y1=float(bb[1]), x2=float(bb[2]), y2=float(bb[3]),
        center_u=float(c[0]), center_v=float(c[1]),
        range_trusted=bool(o.range_trusted), reliable=bool(o.reliable),
        opening_center=bool(o.opening_center),
        opening_verified=None if o.opening_verified is None else bool(o.opening_verified),
        range_sigma_m=_f(o.range_sigma_m), localize_reason=getattr(o, "localize_reason", None) or "",
        partial_range_sigma_m=_f(getattr(o, "partial_range_sigma_m", None)),
        verdict=getattr(o, "verdict", None) or "", verdict_score=_f(getattr(o, "verdict_score", None)),
        verdict_reason=getattr(o, "verdict_reason", None) or "",
        pose_trusted=None if getattr(o, "pose_trusted", None) is None else bool(o.pose_trusted),
        n_corners=-1 if getattr(o, "n_corners", None) is None else int(o.n_corners),
        reproj_max_px=_f(getattr(o, "reproj_max_px", None)),
        merged_junk=bool(getattr(o, "merged_junk", False) or False),
        split_from=-1 if getattr(o, "split_from", None) is None else int(o.split_from),
        far_bearing=bool(getattr(o, "far_bearing", False) or False),
        stacked_half=bool(gd._v2_stacked_half(o)) if from_v2 else False,
    )
    uv = getattr(o, "uv8", None)
    g = getattr(o, "_v2_gc", None)
    if uv is None and g is not None:
        uv = g.uv8
    if uv is not None:
        uv = np.asarray(uv, dtype=np.float64).reshape(8, 2)
        r["uv8_tap"] = [float(v) for v in uv.reshape(-1)]
        r["uv8"] = [float(to_1920(v)) for v in uv.reshape(-1)]
    else:
        r["uv8_tap"] = [math.nan] * 16
        r["uv8"] = [math.nan] * 16
    vis = getattr(o, "vis8", None)
    if vis is None and g is not None:
        vis = g.vis8
    r["vis8"] = [int(v) for v in np.asarray(vis).reshape(-1)] if vis is not None else [0] * 8
    r["src8"] = [str(s) for s in g.src8] if g is not None and getattr(g, "src8", None) is not None else [""] * 8
    r["gc_pose_trusted"] = None if g is None else bool(g.pose_trusted)
    r["gc_reasons"] = [] if g is None else [str(s) for s in (g.reasons or [])]
    r["gc_demoted"] = [] if g is None else [str(s) for s in (g.demoted or [])]
    # the candidate's origin, for the duplicate-representation audit (docs/V3_XRAY.md): a
    # strong-restored component (segment_v2.cpp restore_strong_components) vs a grown one
    cand = getattr(g, "cand", None) if g is not None else None
    r["cand_restored"] = (None if cand is None else
                          any(str(t).startswith("strong-restore") for t in (getattr(cand, "trace", None) or [])))
    r["cand_v3_chroma"] = (None if cand is None else
                            any(str(t).startswith("v3-chroma") for t in (getattr(cand, "trace", None) or [])))
    r["cand_v3_union"] = (None if cand is None else
                           any(str(t).startswith("v3-union") for t in (getattr(cand, "trace", None) or [])))
    r["cand_v3_cref"] = (None if cand is None else
                          any(str(t).startswith("v3-cref") for t in (getattr(cand, "trace", None) or [])))
    ni = getattr(cand, "nested_in", None) if cand is not None else None
    r["cand_nested_in"] = -1 if ni is None else int(ni)
    pose = getattr(g, "pose", None) if g is not None else None
    r["pose_range_m"] = _f(getattr(pose, "range_m", None)) if pose is not None else math.nan
    r["pose_rms_px"] = _f(getattr(pose, "rms_px", None)) if pose is not None else math.nan
    r["pose_n_pts"] = int(getattr(pose, "n_pts", -1)) if pose is not None else -1
    cp = o.corners_px if not from_v2 else None
    if cp is not None:
        cp = np.asarray(cp, dtype=np.float64).reshape(4, 2)
        r["corners4"] = [float(to_1920(v)) for v in cp.reshape(-1)]
    else:
        r["corners4"] = [math.nan] * 8
    r["slot_set"] = slot_set(o.method) if not from_v2 else ""
    if unc is not None:
        r.update(cov_columns(unc, o))
    return r


# ------------------------------------------------------------------- the map join ------
MAP_KEY = ("method", "range_m", "az_deg", "el_deg", "reproj_px", "nx", "ny", "nz")


# MapFusion.offer leaves a sighting's normal as it came for these statuses and replaces it by
# n / max(|n|, 1e-9) for every other (map_fusion.py, the `usable` loop) -- and start_sequence
# publishes mapgate AFTER offer, so the row carries whichever the status implies.
RAW_NORMAL_STATUSES = ("stale", "unused", "normal_tilted")


def map_key(o, delta_rad, cam_offset, t_cap):
    """The published sighting as the replay's mapgate row would carry it: the Sighting the worker
    builds, re-tilted by the pad pitch the way start_sequence._poll_map does, then the columns
    start_sequence publishes, as golden.py writes them. (raw key, key with the normal as
    MapFusion.offer normalises it)."""
    import numpy as np
    import map_fusion
    s = map_fusion.Sighting.from_observation(o, t_cap)
    if delta_rad:
        s = map_fusion.retilt_sighting(s, delta_rad, cam_offset)
    head = (s.method, s.range_m, math.degrees(math.atan2(s.pos_body[1], s.pos_body[0])),
            math.degrees(math.atan2(s.pos_body[2], s.pos_body[0])), s.reproj_px)
    if s.normal_body is None:
        k = tuple(cell(v) for v in head + (0.0, 0.0, 0.0))
        return k, k
    n_off = s.normal_body / max(np.linalg.norm(s.normal_body), 1e-9)
    return (tuple(cell(v) for v in head + tuple(s.normal_body)),
            tuple(cell(v) for v in head + tuple(n_off)))


def read_mapgate(path):
    """{t_cap text: [row dict]} from a golden mapgate.csv.gz (or a run's csv/mapgate.csv)."""
    import csv
    op = gzip.open if path.endswith(".gz") else open
    out = {}
    with op(path, "rt", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["t_cap"], []).append(r)
    return out


def replay_pad_pitch(replay_dir):
    """The replay's measured pad pitch (deg): its run's meta.json camera_pitch.delta_deg."""
    runs = os.path.join(replay_dir, "runs")
    for name in sorted(os.listdir(runs)) if os.path.isdir(runs) else []:
        m = read_meta(os.path.join(runs, name)) or {}
        cp = m.get("camera_pitch") or {}
        if cp.get("delta_deg") is not None and cp.get("ok", True):
            return float(cp["delta_deg"])
    return None


class MapJoin:
    """Published sightings -> the replay's mapgate rows (see the module docstring)."""

    def __init__(self, mapgate, fed_tcaps, delta_deg, cam_offset):
        self.rows = mapgate
        self.fed = set(fed_tcaps)
        self.delta = math.radians(delta_deg) if delta_deg else 0.0
        self.cam_offset = cam_offset
        self.used = set()                       # (t_cap, index) already joined

    def join(self, t_cap_text, t_cap, o):
        if t_cap_text not in self.fed:
            return dict(map_status="not_fed", map_gate="", map_accepted=False, nis=math.nan, nis_f=math.nan,
                        sig_h=math.nan, map_join="none")
        rows = self.rows.get(t_cap_text)
        if not rows:
            return dict(map_status="not_offered", map_gate="", map_accepted=False, nis=math.nan, nis_f=math.nan,
                        sig_h=math.nan, map_join="none")
        k_raw, k_off = map_key(o, self.delta, self.cam_offset, t_cap)
        key = k_raw
        hit, how = None, "none"
        for i, r in enumerate(rows):
            want = k_raw if r["status"] in RAW_NORMAL_STATUSES else k_off
            if (t_cap_text, i) not in self.used and tuple(r[k] for k in MAP_KEY) == want:
                hit, how = i, "exact"
                break
        if hit is None:
            best = None
            for i, r in enumerate(rows):
                if (t_cap_text, i) in self.used or r["method"] != key[0]:
                    continue
                try:
                    da = abs(float(r["az_deg"]) - float(key[2]))
                    de = abs(float(r["el_deg"]) - float(key[3]))
                    dr = abs(float(r["range_m"]) - float(key[1])) / max(float(key[1]), 1e-6)
                except ValueError:
                    continue
                if da < 0.05 and de < 0.05 and dr < 0.01 and (best is None or da + de < best[0]):
                    best = (da + de, i)
            if best is not None:
                hit, how = best[1], "approx"
        if hit is None:
            return dict(map_status="unmatched", map_gate="", map_accepted=False, nis=math.nan, nis_f=math.nan,
                        sig_h=math.nan, map_join="none")
        self.used.add((t_cap_text, hit))
        r = rows[hit]
        return dict(map_status=r["status"], map_gate=str(r["gate"] or ""),
                    map_accepted=r["accepted"] == "1", nis=float(r["nis"]), nis_f=float(r["nis_f"]),
                    sig_h=float(r["sig_h"]), map_join=how)

    def unjoined(self):
        """Fed mapgate rows no published sighting claimed: [(t_cap, row)]."""
        return [(t, r) for t, rs in self.rows.items() for i, r in enumerate(rs) if (t, i) not in self.used]


NO_MAP = dict(map_status="", map_gate="", map_accepted=False, nis=math.nan, nis_f=math.nan, sig_h=math.nan,
              map_join="")


# --------------------------------------------------------------------- the pixels ------
def frames_from_mkv(path, ks=None):
    """(file frame, BGR) of a video, decoded IN ORDER (never seeked: frames not wanted are
    grabbed, as harness.Video does). `ks`: the file frames wanted, increasing; None: all."""
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    pos = 0
    for k_want in (ks if ks is not None else iter(int, 1)):
        if ks is not None:
            while pos < k_want:
                if not cap.grab():
                    return
                pos += 1
        ok, img = cap.read()
        if not ok:
            return
        yield pos, img
        pos += 1


def frames_from_dir(d, first_frame, ks=None):
    """(file frame, BGR) of a variant -- a directory of images named by CAMERA frame, or the
    stored-once form (a lossless mkv described by the directory's variant.json `storage`) --
    in camera-frame order; file frame = camera frame - first_frame. Read through
    tools/learned/augment/variant_io, the one reader of a variant (no second reader here), so
    the detector sees exactly the arrays the eval scores: a 960-tap mkv reaches it unresized
    (the loop below resizes only a frame that is not already 960 wide)."""
    learned = os.path.join(REPO, "tools", "learned")
    if learned not in sys.path:
        sys.path.insert(0, learned)
    try:
        from augment import variant_io
    except ImportError as e:
        raise SystemExit(f"--frames-dir needs tools/learned/augment/variant_io.py ({e})")
    yield from variant_io.frames_from_dir(d, first_frame, ks)


# --------------------------------------------------------------------- the loop --------
def run(run_dir, out, mode="every", frames_fed=None, replay_dir=None, drone=None, calib=None,
        first_frame=None, cam_dt_ms=None, max_frames=None, session_id=None, pad_pitch_deg=None,
        write=True, quiet=False, video=None, frames_dir=None, frame_range=None, gate_detector="V1pV2",
        v2_from=None, net_preds=None, net_tau=0.4, timeline="auto", stride=1, rs_hints=None,
        rs_hint_min_cf=0, gate_upright="body", seq_args=(), pose_cov=None, aux_npz=None, aux_max_range_m=3.0,
        aux_min_score=0.5):
    """Run the adapter over one run. Returns a dict of statistics (and the rows when write=False).

    `video` (another mkv) or `frames_dir` (PNGs named by CAMERA frame) replace the run's camera.mkv
    as the pixels -- a materialised variant such as a blurred 0185 -- while everything else (the
    camera_frame stamps, cam_dt, the calibration, first_frame) still comes from the run itself.
    `frame_range` (lo, hi): only file frames lo <= k < hi.
    `timeline`: "ingest" stamps file frame k from tools/learned ingest's frames_index (PTS-based,
    see ingest_timeline), "count" from camera frame k + first_frame as before, "auto" (default)
    ingest when that file exists and no frames-fed schedule fixes the stamps, else count. A
    schedule (--mode schedule, a frames-fed file, --replay-dir) always counts: it must reproduce
    the replay's own t_cap text.
    `aux_npz` (--gate-detector learned only): amodal_fallback_frames.py's detections of this run, by
    file frame, offered to the learned stage as gate_net.AUX_SOURCE (gate_net "the amodal fallback"):
    one a frame, accepted by its own rule, within aux_max_range_m, at aux_min_score, only where the
    frame published no ranged sighting, through the net's publish chain. <out>/<run>.aux_published.npz
    is the npz with `accepted` = published by that chain (what the corner video draws).
    Under --param DET_NET_AUX_POSE_PUBLISH=true (gate_net) a detection's own pose -- the npz's t_cam, R_cam, cov_t,
    cov_n_deg (amodal_fallback_frames.py writes them) -- is published as a ranged sighting instead; an npz without them
    publishes nothing that way."""
    import cv2
    import numpy as np
    run_dir = os.path.abspath(run_dir)
    run_no = run_number(run_dir)
    drone = drone or os.path.basename(os.path.dirname(run_dir))
    session_id = session_id or f"{drone}_{os.path.basename(run_dir)}"
    if calib is None:
        calib = calibration_for(drone, run_no)
    meta = read_meta(run_dir)
    if first_frame is None:
        first_frame = ((meta or {}).get("video") or {}).get("first_frame")
        if first_frame is None:
            raise SystemExit(f"{run_dir}: no meta.json video.first_frame; pass --first-frame N (measured: "
                             "tools/replay/first_frame_search.py) -- never assumed 0")
    first_frame = int(first_frame)
    gd, det, a = build_detector(drone, calib, gate_detector, gate_upright, seq_args)
    unc = None
    if pose_cov:                       # --pose-cov NOISE.json: every row also carries the sighting's measured covariance
        import pose_uncertainty as pu
        unc = pu.PoseUncertainty(pu.CameraGeometry.from_detector(), pu.GateGeometry.from_detector(),
                                 pu.load_noise_file(pose_cov))
    cur_k, aux_by_k, aux_pub, aux_z, aux_pubd = [None], None, [], None, {}
    if aux_npz:
        if gate_detector != "learned":
            raise SystemExit("--aux-npz is the learned mode's fallback: --gate-detector learned")
        import gate_net
        import numpy as np
        aux_z = dict(np.load(aux_npz))
        aux_by_k = {}
        for i, fid in enumerate(aux_z["frame_id"]):
            aux_by_k.setdefault(int(fid), []).append(dict(
                uv8=aux_z["corners_tap"][i], flag=aux_z["flag"][i], score=float(aux_z["score"][i]),
                range_m=float(aux_z["range_m"][i]), accepted=bool(aux_z["accepted"][i]), idx=i))
            d = aux_by_k[int(fid)][-1]                  # the pose, for DET_NET_AUX_POSE_PUBLISH (unread when it is off)
            d["rel_sigma"] = float(aux_z["rel_sigma"][i])
            if "t_cam" in aux_z and np.all(np.isfinite(aux_z["t_cam"][i])):
                d.update(t=aux_z["t_cam"][i], R=aux_z["R_cam"][i], cov_t=aux_z["cov_t"][i], cov_n_deg=float(aux_z["cov_n_deg"][i]))
            if "head_t" in aux_z and np.all(np.isfinite(aux_z["head_t"][i])):      # the direct pose head (DET_NET_AUX_HEAD_POSE)
                d.update(head_t=aux_z["head_t"][i], head_R=aux_z["head_R"][i], head_cov_t=aux_z["head_cov_t"][i],
                         head_cov_n_deg=float(aux_z["head_cov_n_deg"][i]), head_sig=aux_z["head_sig"][i])
        gate_net.AUX_SOURCE = lambda: aux_by_k.get(cur_k[0], [])
        gate_net.AUX_MAX_RANGE_M, gate_net.AUX_MIN_SCORE = float(aux_max_range_m), float(aux_min_score)
    # --gate-upright level: each frame's vertical from the run's FC attitude at its capture, as the
    # board's worker gets it (gate_detector.upright_for); body: None, the flown calls
    att = FcAttitude.from_log(os.path.join(run_dir, "flight.aigplog")) if gate_upright != "body" else None
    # --v2-from: v2's GateCorners from the pose stage behind a net, or the flown ones re-posed by it
    # (tools/learned/eval/pose_stage.py); everything after det._v2_detect is the flown code
    v2_hook, cur_cf = None, [None]
    if v2_from:
        learned = os.path.join(REPO, "tools", "learned")
        if learned not in sys.path:
            sys.path.insert(0, learned)
        from eval import pose_stage
        net = pose_stage.NetSource(net_preds, net_tau, _pyarrow()) if v2_from == "net" else None
        v2_hook = pose_stage.install(det, gd, v2_from, cur_cf, net)
    import camera_model
    import params
    cam_dt_src = "--cam-dt-ms"
    if cam_dt_ms is None:
        cam_dt_ms = ((meta or {}).get("args") or {}).get("cam_dt_ms")
        cam_dt_src = "meta.json args.cam_dt_ms"
        if cam_dt_ms is None:
            cam_dt_ms, cam_dt_src = a.cam_dt_ms, "this tree's --drone %s --profile course_0185" % drone
    cam_dt_s = float(cam_dt_ms) * 1e-3          # ReplayGateSource: cam_dt_s=a.cam_dt_ms * 1e-3
    stamps = camera_stamps(os.path.join(run_dir, "flight.aigplog"))
    ing = None
    if timeline not in ("auto", "ingest", "count"):
        raise SystemExit(f"--timeline must be auto, ingest or count, got {timeline!r}")
    if timeline != "count" and not frames_fed and not replay_dir and mode == "every":
        ip = ingest_index_path(session_id)
        if os.path.exists(ip):
            ing = ingest_timeline(ip)
            inv_cf, ts_cf = camera_frame_of(stamps)
        elif timeline == "ingest":
            raise SystemExit(f"--timeline ingest: no {ip}")
        else:
            print(f"[v1pv2] {session_id}: no ingest timeline ({ip}); counting from first_frame {first_frame}",
                  flush=True)
    elif timeline == "ingest":
        raise SystemExit("--timeline ingest cannot be used with a frames-fed schedule or --replay-dir")

    fed = None
    if stride != 1 and (mode != "schedule" or stride < 1):
        raise SystemExit("--stride K (K >= 1) is for --mode schedule: it thins the replay's fed frames")
    if not frames_fed and replay_dir:
        ff = replay_dir.rstrip("/\\") + ".frames_fed.csv"     # run.py check --frames-fed's layout
        if os.path.exists(ff):
            frames_fed = ff
    if mode == "schedule":
        if not frames_fed:
            raise SystemExit("--mode schedule needs --frames-fed FILE (run.py --frames-fed)")
        fed = read_frames_fed(frames_fed)
        if stride > 1:      # speed-equivalent: every k-th fed frame (from the first), the rest get no sighting
            fed = fed[::stride]
    elif frames_fed:
        fed = read_frames_fed(frames_fed)
    joiner = None
    if replay_dir:
        mg = os.path.join(replay_dir, "mapgate.csv.gz")
        delta = pad_pitch_deg if pad_pitch_deg is not None else replay_pad_pitch(replay_dir)
        if delta is None:
            raise SystemExit(f"{replay_dir}: no runs/*/meta.json camera_pitch.delta_deg; pass --pad-pitch-deg")
        if fed is None:
            raise SystemExit(f"--replay-dir: no {replay_dir}.frames_fed.csv; pass --frames-fed")
        joiner = MapJoin(read_mapgate(mg), [t for t, _ in fed], delta, camera_model.CAM_OFFSET_BODY)
        pad_pitch_deg = delta
    want = None
    if mode == "schedule":
        want = [(f - first_frame, t) for t, f in fed]          # (file frame, t_cap text), in order
        if any(want[i][0] >= want[i + 1][0] for i in range(len(want) - 1)):
            raise SystemExit(f"{frames_fed}: the fed frames are not strictly increasing")

    want_t = None
    if want is not None:
        want_t = dict(want)
    ks = None if want is None else [k for k, _ in want]
    if frame_range is not None:
        lo, hi = frame_range
        ks = [k for k in (ks if ks is not None else range(lo, hi)) if lo <= k < hi]
    if frames_dir:
        src = frames_from_dir(frames_dir, first_frame, ks)
        pixels = os.path.abspath(frames_dir)
    else:
        pixels = os.path.abspath(video or os.path.join(run_dir, "camera.mkv"))
        src = frames_from_mkv(pixels, ks)
    hints = None
    if rs_hints == "variant":
        if not frames_dir:
            raise SystemExit("--rs-hints variant needs --frames-dir (the variant's frames.jsonl)")
        hints = variant_hints(frames_dir, rs_hint_min_cf)
    elif rs_hints:
        hints = file_hints(rs_hints, rs_hint_min_cf)
    n_hinted = 0
    rows, frames = [], []
    n_decoded, n_proc = 0, 0
    for k, img in src:
        if max_frames is not None and n_proc >= max_frames:
            break
        n_decoded += 1
        if img.shape[1] != TAP_W:
            img = cv2.resize(img, (TAP_W, TAP_H), interpolation=cv2.INTER_LINEAR)
        img = np.ascontiguousarray(img)
        if ing is not None:
            t_frame = ing.get(k)
            cf = _cf_for(t_frame, inv_cf, ts_cf) if t_frame is not None else None
            cf = -1 if cf is None else cf
        else:
            cf = k + first_frame
            t_frame = stamps.get(cf)
        t_cap = (t_frame + cam_dt_s) if t_frame is not None else math.nan
        t_text = cell(t_cap) if t_frame is not None else ""
        if want_t is not None and t_text != want_t[k]:
            raise SystemExit(f"file frame {k} (camera frame {cf}): t_cap {t_text} here, {want_t[k]} in the "
                             "frames-fed file -- first_frame or cam_dt differ from the replay's")
        _t0 = time.perf_counter()
        cur_cf[0] = cf
        cur_k[0] = k
        hint = None if hints is None else hints.get(cf)
        n_hinted += hint is not None
        # the vertical is turned through the mount's REAL tilt: the file's plus the pad's correction, as the board's
        # worker gets it (CameraGateSource.sync_tilt); --pad-pitch-deg or the replay's own meta, else the file's
        up = (gd.upright_for(*att(t_cap), math.radians(float(pad_pitch_deg or 0.0)))
              if (att is not None and t_frame is not None) else None)
        pub, first, v2 = frame_rows(gd, det, img, hint, up)
        aux_pub += [o._aux_idx for o in pub if getattr(o, "_aux_idx", None) is not None]
        aux_pubd.update({o._aux_pub["idx"]: o._aux_pub for o in pub if getattr(o, "_aux_pub", None) is not None})
        det_ms = 1e3 * (time.perf_counter() - _t0)      # wall, this process: the V3 sweep's latency read
        n_proc += 1
        rank = {id(o): i for i, o in enumerate(pub)}
        seen = set()
        cands = [(o, False) for o in first] + [(o, True) for o in v2]
        extra = [o for o in pub if id(o) not in {id(x) for x, _ in cands}]
        cands += [(o, str(o.method).startswith("v2")) for o in extra]   # never expected; kept if it happens
        n_pub_fed = 0
        for ci, (o, from_v2) in enumerate(cands):
            if id(o) in seen:
                continue
            seen.add(id(o))
            r = dict(session_id=session_id, frame_id=k, camera_frame=cf, t_cap_s=t_cap,
                     src=src_of(o.method, from_v2), cand_idx=ci, published=id(o) in rank,
                     out_rank=rank.get(id(o), -1), filter_k=int(getattr(det, "_v2_filter_k", -1)))
            r.update(obs_row(gd, o, from_v2, unc))
            if joiner is not None and r["published"]:
                r.update(joiner.join(t_text, t_cap, o))
                n_pub_fed += 1
            elif joiner is not None:
                r.update(dict(NO_MAP, map_status="unpublished", map_join="none"))
            else:
                r.update(NO_MAP)
            rows.append(r)
        frames.append(dict(session_id=session_id, frame_id=k, camera_frame=cf, t_cap_s=t_cap,
                           fed=(t_text in joiner.fed) if joiner is not None else (want is not None),
                           n_published=len(pub), n_classical=len(first), n_v2=len(v2), n_extra=len(extra),
                           filter_k=int(getattr(det, "_v2_filter_k", -1)), det_ms=det_ms))
        if not quiet and n_proc % 500 == 0:
            print(f"[v1pv2] {session_id}: {n_proc} frames, {len(rows)} rows", flush=True)
    if v2_hook is not None:
        print(f"[v1pv2] --v2-from {v2_from}: {json.dumps(v2_hook)}", flush=True)
    union_gate = _union_gate_columns(frames)
    stats = dict(session_id=session_id, run_dir=run_dir, pixels=pixels, mode=mode, frames_decoded=n_decoded,
                 gate_detector=gate_detector, v2_from=v2_from, net_preds=net_preds,
                 net_tau=net_tau if v2_from == "net" else None, v2_hook=v2_hook,
                 frames_processed=n_proc, frames_fed=None if fed is None else len(fed), rows=len(rows),
                 stride=int(stride),
                 first_frame=first_frame, cam_dt_ms=float(cam_dt_ms), cam_dt_source=cam_dt_src,
                 timeline="ingest" if ing is not None else "count",
                 calibration=camera_model.DET_CALIB_JSON, pad_pitch_deg=pad_pitch_deg, gate_upright=gate_upright)
    if hints is not None:
        stats["rs_hints"] = dict(source=rs_hints, min_cf=int(rs_hint_min_cf), frames_hinted=int(n_hinted),
                                 rs_correct=bool(params.get("DET_RS_CORRECT", live=True)))
    if union_gate is not None:
        stats["union_gate"] = union_gate
    if aux_npz:
        stats["aux"] = dict(npz=os.path.abspath(aux_npz), max_range_m=float(aux_max_range_m),
                            min_score=float(aux_min_score), published=len(aux_pub),
                            published_frames=len({int(aux_z["frame_id"][i]) for i in aux_pub}))
        if params.get("DET_NET_AUX_POSE_PUBLISH", live=True):
            stats["aux"].update(pose_publish=True, rel_max=float(params.get("DET_NET_AUX_REL_MAX", live=True)),
                                pose_range_m=[float(params.get("DET_NET_AUX_POSE_MIN_RANGE_M", live=True)),
                                              float(params.get("DET_NET_AUX_POSE_MAX_RANGE_M", live=True))])
    if joiner is not None:
        stats["mapgate_unjoined"] = len(joiner.unjoined())
        # which replay the map_gate/map_status columns came from: containment.py refuses to compare
        # map_gate across two different replays (docs/V3_XRAY.md "Containment against one replay")
        stats["replay_dir"] = os.path.realpath(replay_dir)
    side = sidecar(stats, calib_path=camera_model.DET_CALIB_JSON, params_rows=params.export())
    if write:
        os.makedirs(out, exist_ok=True)
        base = os.path.join(out, os.path.basename(run_dir))
        write_parquet(rows, base + ".parquet")
        write_parquet(frames, base + ".frames.parquet")
        with open(base + ".json", "w", encoding="utf-8") as fh:
            json.dump(side, fh, indent=1, sort_keys=True)
        if aux_npz:
            import numpy as np
            z = dict(aux_z)
            z["accepted_by_rule"] = z["accepted"]
            z["accepted"] = np.isin(np.arange(len(z["frame_id"])), np.array(sorted(set(aux_pub)), int))
            # what each published row published (gate_net's _aux_pub): pub_src "" (not published) / pose_head / corner_pnp /
            # corner_v2chain, and for the two pose sources the published pose (OpenCV camera frame) -- draw THAT, not corners_tap
            n = len(z["frame_id"])
            z["pub_src"] = np.array([aux_pubd[i]["src"] if i in aux_pubd else "" for i in range(n)])
            for k, shp in (("t", (3,)), ("R", (3, 3)), ("cov_t", (3, 3)), ("cov_n_deg", ()), ("rel_sigma", ())):
                z["pub_" + k] = np.stack([np.asarray(aux_pubd[i][k], float).reshape(shp)
                                          if (i in aux_pubd and aux_pubd[i].get(k) is not None) else np.full(shp, np.nan) for i in range(n)]) \
                    if n else np.zeros((0,) + shp)
            meta = json.loads(str(z["meta"]))
            meta.update(published_by="v1pv2_frames --aux-npz (gate_net.LearnedStage._aux)",
                        aux_max_range_m=float(aux_max_range_m), aux_min_score=float(aux_min_score))
            z["meta"] = json.dumps(meta)
            np.savez_compressed(base + ".aux_published.npz", **z)
        if not quiet:
            print(f"[v1pv2] {session_id}: {n_proc} frames, {len(rows)} rows -> {base}.parquet", flush=True)
    return dict(stats=stats, sidecar=side, rows=rows, frames=frames, joiner=joiner)


def _union_gate_columns(frames):
    """DET_V3_UNION_ARMS' frame gate (gate_v2_core.hpp SegmentConfig::union_gate_w_px): the native
    core's per-frame record -- the measured median edge width in full-resolution px, whether the frame
    had no flown candidate, why the arms ran (0 no, 1 blur, 2 no-candidate cadence, 3 ungated) --
    as the frames table's union_w_px / union_nocand / union_fired, and their counts. None with no arm."""
    try:
        import gate_v2_native as g2
    except ImportError:
        return None
    hist = []
    for c in getattr(g2, "_CORES", {}).values():
        if hasattr(c, "union_gate_hist"):
            hist += [tuple(h) for h in c.union_gate_hist()]
    if not hist:
        return None
    out = dict(records=len(hist), frames=len(frames),
               fired_blur=sum(1 for h in hist if h[2] == 1), fired_nocand=sum(1 for h in hist if h[2] == 2),
               fired_ungated=sum(1 for h in hist if h[2] == 3), nocand=sum(1 for h in hist if h[1]),
               measured=sum(1 for h in hist if h[0] == h[0]))
    out["fire_rate"] = (out["fired_blur"] + out["fired_nocand"] + out["fired_ungated"]) / len(hist)
    if len(hist) == len(frames):          # one record per processed frame, in order
        for f, (w, nc, fi) in zip(frames, hist):
            f.update(union_w_px=float(w), union_nocand=bool(nc), union_fired=int(fi))
    else:
        out["columns"] = "not written: records and frames differ in number"
    return out


def _git_head():
    """(commit, dirty) of this checkout. `git` first; when it cannot read the checkout (a worktree
    made by Windows git names its gitdir `C:/...`, which WSL's git refuses) the commit is read off
    .git by hand and `dirty` is None (unknown)."""
    try:
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", REPO, "rev-parse", "HEAD"],
                           capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            d = subprocess.run(["git", "-c", "safe.directory=*", "-C", REPO, "status", "--porcelain",
                                "--untracked-files=no"], capture_output=True, text=True)
            return r.stdout.strip(), (d.stdout.strip() != "") if d.returncode == 0 else None
    except OSError:
        pass

    def path(p):
        p = p.strip()
        if len(p) > 2 and p[1] == ":" and os.sep == "/":         # C:/x -> /mnt/c/x
            p = "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")
        return p
    try:
        g = os.path.join(REPO, ".git")
        if os.path.isfile(g):
            g = path(open(g, encoding="utf-8").read().split("gitdir:", 1)[1])
        common = g
        if os.path.exists(os.path.join(g, "commondir")):
            c = path(open(os.path.join(g, "commondir"), encoding="utf-8").read())
            common = c if os.path.isabs(c) else os.path.normpath(os.path.join(g, c))
        head = open(os.path.join(g, "HEAD"), encoding="utf-8").read().strip()
        if not head.startswith("ref:"):
            return head, None
        ref = head.split(None, 1)[1]
        for base in (g, common):
            f = os.path.join(base, ref)
            if os.path.exists(f):
                return open(f, encoding="utf-8").read().strip(), None
        for line in open(os.path.join(common, "packed-refs"), encoding="utf-8"):
            if line.strip().endswith(" " + ref):
                return line.split()[0], None
    except (OSError, IndexError):
        pass
    return "", None


def sidecar(stats, calib_path, params_rows):
    import cv2
    import numpy as np
    commit, dirty = _git_head()
    fc = os.path.join(REPO, "flight_client")
    builds = {}
    for n in sorted(os.listdir(fc)):
        if n.endswith(".build-hash"):
            with open(os.path.join(fc, n), encoding="utf-8") as fh:
                builds[n[:-len(".build-hash")]] = fh.read().strip()
    blob = json.dumps(params_rows, sort_keys=True, default=str).encode("utf-8")
    with open(calib_path, "rb") as fh:
        calib_sha1 = hashlib.sha1(fh.read()).hexdigest()[:12]
    return dict(stats, pq2_commit=commit, pq2_dirty=dirty,
                params_export_sha256=hashlib.sha256(blob).hexdigest(), params_export=params_rows,
                native_build_hash=builds, calibration_sha1=calib_sha1,
                cv2=cv2.__version__, numpy=np.__version__, python=sys.version.split()[0],
                tool="tools/replay/v1pv2_frames.py")


def _pyarrow():
    try:
        import pyarrow
        import pyarrow.parquet  # noqa: F401
    except ImportError:
        import site
        sys.path.append(site.getusersitepackages())
        import pyarrow
        import pyarrow.parquet  # noqa: F401
    return pyarrow


def write_parquet(rows, path):
    pa = _pyarrow()
    if not rows:
        pa.parquet.write_table(pa.table({}), path)
        return
    cols = list(rows[0].keys())
    table = pa.table({c: [r.get(c) for r in rows] for c in cols})
    pa.parquet.write_table(table, path)


# ------------------------------------------------------------------- the summary ------
def summary(rows, n_frames):
    """The counts the V3 bar is read against, as lines: published and v2 candidates per frame,
    the verdict mix of v2's candidates, the published sightings by map_status (when joined), and
    the published-but-not-accepted pool."""
    import collections
    pub = [r for r in rows if r["published"]]
    v2 = [r for r in rows if r["src"] == "v2"]
    n = max(int(n_frames), 1)
    out = [f"frames {n_frames}, rows {len(rows)}, published {len(pub)} ({len(pub) / n:.3f}/frame), "
           f"v2 candidates {len(v2)} ({len(v2) / n:.3f}/frame), classical rows "
           f"{sum(1 for r in rows if r['src'] != 'v2')} ({sum(1 for r in rows if r['src'] != 'v2') / n:.3f}/frame)"]
    vm = collections.Counter(r["verdict"] or "-" for r in v2)
    out.append("v2 verdict: " + ", ".join(f"{k} {c} ({c / max(len(v2), 1):.1%})" for k, c in vm.most_common()))
    out.append("published by src: " + ", ".join(f"{k} {c}" for k, c in
                                               collections.Counter(r["src"] for r in pub).most_common()))
    ms = collections.Counter(r.get("map_status") or "" for r in pub)
    if set(ms) != {""}:
        out.append("published by map_status: " + ", ".join(f"{k} {c}" for k, c in ms.most_common()))
        acc = sum(1 for r in pub if r.get("map_accepted"))
        offered = [r for r in pub if r.get("map_status") not in ("", "not_fed", "not_offered", "unmatched")]
        rej = [r for r in offered if not r.get("map_accepted")]
        out.append(f"accepted by the map fusion {acc}; offered and not accepted {len(rej)} "
                   f"(no_match {sum(1 for r in rej if r['map_status'] == 'no_match')}: resolved to no gate)")
    return out


def read_parquet_rows(path):
    pa = _pyarrow()
    rows = pa.parquet.read_table(path).to_pylist()
    fp = path[:-len(".parquet")] + ".frames.parquet"
    n_frames = pa.parquet.read_metadata(fp).num_rows if os.path.exists(fp) else len({r["frame_id"] for r in rows})
    return rows, n_frames


def export_pngs(video, out_dir, first_frame, lo, hi):
    """File frames lo <= k < hi of `video` as lossless PNGs named by camera frame (k + first_frame):
    the layout --frames-dir reads. Decoded in order. Returns the count written."""
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for k, img in frames_from_mkv(video, list(range(lo, hi))):
        cv2.imwrite(os.path.join(out_dir, "%06d.png" % (k + first_frame)), img)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="the run directory, or DRONE/RUN under the recorded runs' root")
    ap.add_argument("--out", required=True, help="output directory: <run>.parquet, <run>.frames.parquet, <run>.json")
    ap.add_argument("--mode", choices=("every", "schedule"), default="every")
    ap.add_argument("--frames-fed", help="run.py --frames-fed's file: the frames the replay fed, in order")
    ap.add_argument("--replay-dir", help="a replay's output (run.py one/check --keep): join to its mapgate.csv.gz")
    ap.add_argument("--pad-pitch-deg", type=float, help="the replay's pad pitch, when its runs/ is not kept; with "
                    "--gate-upright level it also turns the attitude vertical through the mount's real tilt (the board's)")
    ap.add_argument("--flightlogs", help="the recorded runs' root (else local.yaml's flightlogs:)")
    ap.add_argument("--drone", help="default: the run directory's parent")
    ap.add_argument("--calib", help="calibration JSON (default: by run number, calibration_for)")
    ap.add_argument("--first-frame", type=int, help="override meta.json video.first_frame")
    ap.add_argument("--cam-dt-ms", type=float, help="override meta.json args.cam_dt_ms")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--stride", type=int, default=1,
                    help="--mode schedule: keep every k-th fed frame from the first (the speed-equivalent "
                         "replay: k times fewer frames per metre; the IMU and the dynamics stay the flown ones)")
    ap.add_argument("--session-id")
    ap.add_argument("--video", help="another video in place of the run's camera.mkv (a materialised variant)")
    ap.add_argument("--frames-dir", help="a directory of frames named by camera frame (NNNNNN.png) in place of camera.mkv")
    ap.add_argument("--frame-range", help="LO:HI -- only file frames LO <= k < HI")
    ap.add_argument("--summary", action="store_true", help="print the counts the V3 bar is read against")
    import params
    ap.add_argument("--pose-cov", metavar="NOISE_JSON", help="flight_client/corner_noise_pq2.json (pose_uncertainty.load_noise_file): "
                    "add the measured-covariance columns (map_fusion.COV_COLUMNS) to every row")
    params.add_cli(ap)          # --param NAME=VALUE: a detector variant (DET_V3_XR_ENABLE=1, ...)
    ap.add_argument("--gate-detector", default="V1pV2", help="the detector mode (start_sequence --gate-detector; "
                    "V3 = V1pV2 + flight_client/detector_presets.py's parameters)")
    ap.add_argument("--rs-hints", help="DET_RS_CORRECT's per-frame motion: `variant` = the "
                    "racing-speed variant's own (frames.jsonl, x k); or a JSONL file of the board's hints "
                    "(tools/amodal_corners/gsc/rsfix/rs_hints.py: camera_frame + hint); needs --param DET_RS_CORRECT=1 to act")
    ap.add_argument("--rs-hint-min-cf", type=int, default=0,
                    help="no hint at or below this camera frame (524: 0185's pad, read at 1x by run_pad.py)")
    ap.add_argument("--v2-from", choices=("repose", "repose-corners", "repose-take-s", "repose-take-m",
                                          "repose-take-c", "repose-take-mc", "repose-take-sc", "net"),
                    help="v2's corners re-posed by tools/learned/eval/pose_stage.py (repose*: the stand-in's proof, "
                         "its module docstring) or a net's corners through it (net)")
    ap.add_argument("--net-preds", help="--v2-from net: eval/net_preds.py's parquet")
    ap.add_argument("--net-tau", type=float, default=0.4, help="--v2-from net: the instance score threshold")
    ap.add_argument("--gate-upright", choices=("body", "level"), default="body",
                    help="start_sequence --gate-upright: level = every normal test against the world's vertical at "
                         "the frame's capture, from the run's own fc_attitude records (FcAttitude); body = the flown test")
    ap.add_argument("--seq-args", default="", help="more start_sequence options for the detector's configuration, one "
                    "string (e.g. \"--hover-alt 0.4\": the 25 deg up racing camera's blind-start check)")
    ap.add_argument("--aux-npz", help="--gate-detector learned: amodal_fallback_frames.py's npz, offered as the "
                    "learned stage's gated fallback (gate_net.AUX_SOURCE); writes <run>.aux_published.npz")
    ap.add_argument("--aux-max-range", type=float, default=3.0, help="--aux-npz: the farthest range offered (m)")
    ap.add_argument("--aux-min-score", type=float, default=0.5, help="--aux-npz: the lowest instance score offered")
    ap.add_argument("--timeline", choices=("auto", "ingest", "count"), default="auto",
                    help="file frame -> t_cap: tools/learned ingest's PTS timeline (auto: when its "
                         "frames_index exists and no schedule is given) or counting from first_frame")
    a = ap.parse_args()
    params.apply_cli(a, "v1pv2_frames --param")     # before build_detector imports anything
    fr = tuple(int(x) for x in a.frame_range.split(":")) if a.frame_range else None
    res = run(resolve_run(a.run, a.flightlogs), a.out, mode=a.mode, frames_fed=a.frames_fed,
              replay_dir=a.replay_dir, drone=a.drone, calib=a.calib, first_frame=a.first_frame,
              cam_dt_ms=a.cam_dt_ms, max_frames=a.max_frames, session_id=a.session_id,
              pad_pitch_deg=a.pad_pitch_deg, video=a.video, frames_dir=a.frames_dir, frame_range=fr,
              gate_detector=a.gate_detector, v2_from=a.v2_from, net_preds=a.net_preds, net_tau=a.net_tau,
              timeline=a.timeline, stride=a.stride, rs_hints=a.rs_hints,
              rs_hint_min_cf=a.rs_hint_min_cf, gate_upright=a.gate_upright, seq_args=a.seq_args.split(),
              pose_cov=a.pose_cov,
              aux_npz=a.aux_npz, aux_max_range_m=a.aux_max_range, aux_min_score=a.aux_min_score)
    print(json.dumps({k: v for k, v in res["stats"].items()}, indent=1))
    if a.summary:
        print("\n".join(summary(res["rows"], res["stats"]["frames_processed"])))
    return 0


def summary_main(argv):
    """`v1pv2_frames.py summary OUT/RUN.parquet`: the summary of an existing output, no detector."""
    for p in argv:
        rows, n = read_parquet_rows(p)
        print(p)
        print("\n".join("  " + x for x in summary(rows, n)))
    return 0


def restamp_main(argv):
    """`v1pv2_frames.py restamp OUT/RUN.parquet RUN_DIR [--index FRAMES_INDEX]`: re-emit an existing
    output's t_cap_s and camera_frame from the ingest timeline, frame_id and every other cell
    unchanged: t_cap_s = t_s(frame_id) + the output's own cam_dt_ms (its .json), camera_frame the
    camera_frame record at t_s (-1 if none). Both parquets and the .json (`timeline`, `restamped`)
    are rewritten."""
    ap = argparse.ArgumentParser(prog="v1pv2_frames.py restamp")
    ap.add_argument("parquet")
    ap.add_argument("run_dir")
    ap.add_argument("--index", help="default: tools/learned/data/frames_index_<session>.parquet")
    a = ap.parse_args(argv)
    pa = _pyarrow()
    import csv
    import numpy as np
    base = a.parquet[:-len(".parquet")]
    with open(base + ".json", encoding="utf-8") as fh:
        side = json.load(fh)
    st = side.get("stats", side)
    sid, cam_dt = st["session_id"], float(st["cam_dt_ms"]) * 1e-3
    ing = ingest_timeline(a.index or ingest_index_path(sid))
    stamps = {}
    cam_csv = os.path.join(a.run_dir, "csv", "camera_frame.csv")
    if os.path.exists(cam_csv):
        with open(cam_csv, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                stamps[int(r["frame"])] = (int(r["timestamp_ns"]) / 1e9 if r.get("timestamp_ns")
                                           else float(r["t_mono_s"]))
    else:                                       # a run never exported to CSV: its log
        stamps = camera_stamps(os.path.join(a.run_dir, "flight.aigplog"))
    inv, ts = camera_frame_of(stamps)
    moved = {}
    for path in (base + ".parquet", base + ".frames.parquet"):
        t = pa.parquet.read_table(path)
        fid = t.column("frame_id").to_pylist()
        old = np.array([np.nan if v is None else v for v in t.column("t_cap_s").to_pylist()], float)
        new_t, new_cf = [], []
        for k in fid:
            tf = ing.get(int(k))
            new_t.append(float("nan") if tf is None else tf + cam_dt)
            cf = _cf_for(tf, inv, ts) if tf is not None else None
            new_cf.append(-1 if cf is None else int(cf))
        d = np.array(new_t, float) - old
        moved[os.path.basename(path)] = dict(
            rows=len(fid), median_shift_s=(float(np.nanmedian(d)) if np.isfinite(d).any() else None),
            nan_t_cap=int(np.isnan(np.array(new_t, float)).sum()))
        t = t.set_column(t.schema.get_field_index("t_cap_s"), "t_cap_s", pa.array(new_t, pa.float64()))
        t = t.set_column(t.schema.get_field_index("camera_frame"), "camera_frame", pa.array(new_cf, pa.int64()))
        pa.parquet.write_table(t, path)
    st["timeline"] = "ingest"
    st["restamped"] = moved
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(side, fh, indent=1)
    print(json.dumps({sid: moved}))
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["summary"]:
        sys.exit(summary_main(sys.argv[2:]))
    if sys.argv[1:2] == ["restamp"]:
        rc = restamp_main(sys.argv[2:])
    else:
        rc = main()
    # Every output is written and closed by now (run() writes the parquets and the json sidecar
    # before returning). Skip the interpreter's teardown: pyarrow 11's static destructors segfault
    # there intermittently (libarrow.so.1100, exit 139), and WSL writes a ~1 GB crash dump each time.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(rc or 0))
