"""A hand-carried walk that never happened: the rehearsal for ./walk-course and the truth tools/slam/test_walk.py scores against.

The walk is built forward from a truth the solver never sees: a course's gates (PQ1's by default, or any track: tools/slam/tracks.py), a
person's path past them with stops, footsteps and hand wobble, the IMU from that motion, a disarmed Betaflight's accelerometer-led attitude,
and every gate corner rendered through gollum's real lens file, with the mount tilted away from what the file says. It is written out as the
CSVs a walk's log exports to, so gate_slam.load_walk reads it like a real one, with the course beside them (track.json, a course map) and
what the walk really did (truth.json: each gate's true crossings). It proves the pipeline, not a real walk: a rendered corner has no glare,
no blur and no detector error in it.

    python tools/slam/synthetic_walk.py OUT_DIR
    python tools/slam/synthetic_walk.py OUT_DIR --track oval --pattern full --max-off-axis 60 --occlusion
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import camera_measure as cm                           # noqa: E402
import gate_slam as gs                                # noqa: E402
import tracks                                         # noqa: E402

CALIB = REPO / "calibration" / "gollum" / "camera_intrinsics.json"
TAP = 960
TILT_ERROR = math.radians(3.51)                       # gollum's file says -2.2 deg, and 0185 flew at +1.31
SIGMA_PX = 0.7


def camera():
    return cm.Camera.from_file(CALIB).scaled(TAP)


def course(track=None):
    """A course's openings in race order: (label, centre, through axis). The default is the PQ1 map's 11; `track` is anything
    tracks.course_map takes (a name, random:SEED, pq1, a course map file)."""
    return tracks.openings(tracks.course_map(track or "pq1"))


def load_track(track=None):
    """The course a walk is made on: its course map, its openings, and the open floor turned on by --pattern middle (PQ1's MIDDLE_SPOTS;
    a track's walk.middle_spots, else the middle of its gates)."""
    m = tracks.course_map(track or "pq1")
    spots = MIDDLE_SPOTS if (track or "pq1") == "pq1" else tuple(tuple(x) for x in m.get("walk", {}).get("middle_spots", ()))
    gates = tracks.openings(m)
    if not spots:
        spots = (tuple(np.mean([c[:2] for _, c, _ in gates], axis=0)),)
    return dict(name=str(track or "pq1"), map=m, gates=gates, middle=spots)


def minjerk(u):
    return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5


PATTERNS = ("gates", "open", "middle", "full")
# middle: the open floor inside the course, nowhere near a gate's axis (N, E, m): the east loop's middle, between the
# loops, the west loop's middle
MIDDLE_SPOTS = ((12.4, 10.2), (1.5, 11.0), (-9.7, 11.9))
CLEAR_NEAR_M, CLEAR_KEEP_M = 1.9, 2.6      # a leg passing nearer a gate's centre than NEAR goes round it at KEEP (the frame is 2.7 m wide)
REACH_M = 2.2                              # an opening centred higher above the floor is out of reach: gone round, not through


def _round_gates(a, b, centres, depth=0):
    """Waypoints strictly between a and b that keep the walk clear of every gate's frame: the first gate the straight leg
    passes within CLEAR_NEAR_M of (in plan) is gone round at CLEAR_KEEP_M, on the side the leg already passes it, and
    the two halves are checked again."""
    ab = b[:2] - a[:2]
    ll = float(ab @ ab)
    if ll < 1e-6 or depth > 4:
        return []
    first = None
    for c in centres:
        u = float((c[:2] - a[:2]) @ ab / ll)
        if not 0.0 < u < 1.0:
            continue
        off = a[:2] + u * ab - c[:2]
        if np.linalg.norm(off) < CLEAR_NEAR_M and (first is None or u < first[0]):
            first = (u, c, off)
    if first is None:
        return []
    _, c, off = first
    d = float(np.linalg.norm(off))
    side = off / d if d > 1e-6 else np.array([-ab[1], ab[0]]) / math.sqrt(ll)
    w = np.r_[c[:2] + CLEAR_KEEP_M * side, a[2]]
    # a way round that lands at another gate (a double-wide pair's neighbour) goes round the other side
    if any(np.linalg.norm(w[:2] - o[:2]) < CLEAR_NEAR_M for o in centres if np.linalg.norm(o[:2] - c[:2]) > 1e-6):
        w = np.r_[c[:2] - CLEAR_KEEP_M * side, a[2]]
    return _round_gates(a, w, centres, depth + 1) + [w] + _round_gates(w, b, centres, depth + 1)


def person_walk(seed=0, dt=0.005, pattern="gates", track=None):
    """The path, from the floor at the start box. Returns t, p, psi, roll, pitch.

    gates: to a stand 3.5 m before each gate (a stop, facing it), through it, and on: the walk-the-course.md walk.
    open:  never through a gate. A stand 4 m before each gate (a stop, facing it); round its side, 2.4 m from its centre;
           a stand 4 m behind it (a stop, facing back at it); there a turn on the spot in six 60 deg steps, each held
           1.3 s, so the gates around are seen and each hold is a stop. The way each gate is walked through is then not
           in the walk (gate_slam.axis_directions).
    full:  the whole of walk-the-course.md's walk: a stand 3.5 m before each gate (a stop, facing it), through it to a
           stand 4 m behind it, a turn to face back at it (a stop), and the turn on the spot; at the end, back to the
           first gate's front stand (a stop), so the walk ends where it began and sees the first gate again.
    middle: only the open floor in the middle of the course (load_track's middle spots), a full turn on the spot at each
           in twelve 30 deg steps, each held 1.3 s: most gates are then seen from well off their axis.

    Every leg from one gate to the next goes round any gate in its way (_round_gates). An opening standing on a lower one
    (tracks.stacked_on: PQ1's 9t) is not walked to: it is seen from the lower one's stands. Any other opening centred
    more than REACH_M above the floor is gone round, as `open` does, whatever the pattern. `track`: tracks.course_map's
    spec (default PQ1)."""
    if pattern not in PATTERNS:
        raise ValueError(f"pattern {pattern!r}: one of {PATTERNS}")
    tr = load_track(track)
    gates = tr["gates"]
    on_top = tracks.stacked_on(gates)
    legs = []
    here = np.array([0.0, 0.0, -0.085])
    yaw = 0.0
    hand = -1.2
    t_pad = 12.0
    centres = [c for _, c, _ in gates]

    def walk_to(wp, face, dwell, via=True):
        nonlocal here
        for w in (_round_gates(here, wp, centres) if via else []) + [wp]:
            d = np.linalg.norm(w - here)
            legs.append((here, w, max(2.5, 1.875 * d / 1.3), math.atan2(*(face - w)[[1, 0]]), dwell if w is wp else 0.0))
            here = w

    for n_, e_ in (tr["middle"] if pattern == "middle" else ()):
        spot = np.array([n_, e_, hand])
        walk_to(spot, spot + np.array([1.0, 0.0, 0.0]), 1.3)
        for i in range(1, 13):
            legs.append((spot, spot, 1.2, math.radians(30.0 * i), 1.3))
    first = None
    for name, c, a in (gates if pattern != "middle" else ()):
        if name in on_top:                # above reach, on another gate: only seen, from that one's stands
            continue
        reach = -c[2] <= REACH_M
        ch = np.array([c[0], c[1], hand])
        if pattern == "gates" and reach:
            walk_to(ch - 3.5 * a, c, 3.0)
            walk_to(ch + 2.0 * a, c + 6.0 * a, 1.2, via=False)
            continue
        if pattern == "full" and reach:
            first = first if first is not None else (ch, c, a)
            walk_to(ch - 3.5 * a, c, 3.0)
            back = ch + 4.0 * a
            walk_to(back, c + 8.0 * a, 0.0, via=False)      # through it, looking on
            y0 = math.atan2(*(c - back)[[1, 0]])
            legs.append((back, back, 1.5, y0, 3.0))        # turn to face back at it, and stop
        else:
            side = np.array([-a[1], a[0], 0.0])
            side /= np.linalg.norm(side)
            if any(np.linalg.norm((ch + 2.4 * side - o)[:2]) < CLEAR_NEAR_M for o in centres):   # a neighbour on that side
                side = -side
            walk_to(ch - 4.0 * a, c, 3.0)
            walk_to(ch + 2.4 * side, c, 0.0, via=False)
            back = ch + 4.0 * a
            walk_to(back, c, 3.0, via=False)
            y0 = math.atan2(*(c - back)[[1, 0]])
        if pattern in ("open", "full"):
            for i in range(1, 7):         # the turn on the spot
                legs.append((back, back, 1.5, y0 + math.radians(60.0 * i), 1.3))
    if pattern == "full" and first is not None:     # back to where it began: the first gate seen again closes the loop
        ch, c, a = first
        walk_to(ch - 3.5 * a, c, 3.0)
    n_total = int((t_pad + sum(l[2] + l[4] for l in legs) + 2.0) / dt)
    t = np.arange(n_total) * dt
    p = np.tile(np.array([0.0, 0.0, -0.085]), (n_total, 1))
    psi = np.zeros(n_total)
    moving = np.zeros(n_total)
    k = int(t_pad / dt)
    for a, b, T, y1, dwell in legs:
        n = int(T / dt)
        u = np.arange(n) / n
        s = minjerk(u)
        p[k:k + n] = a + np.outer(s, b - a)
        dy = (y1 - yaw + math.pi) % (2 * math.pi) - math.pi
        psi[k:k + n] = yaw + dy * minjerk(np.minimum(u / 0.5, 1.0))
        moving[k:k + n] = 30.0 * (u * (1 - u)) ** 2 / 1.875
        yaw = yaw + dy
        k += n
        m = int(dwell / dt)
        p[k:k + m] = b
        psi[k:k + m] = yaw
        k += m
    p[k:] = p[k - 1]
    psi[k:] = yaw
    # a person: footsteps up and down and side to side, the hands wobbling, all only while walking
    rng = np.random.default_rng(seed)
    ph1, ph2 = rng.uniform(0, 6.28, 2)
    p[:, 2] += 0.015 * moving * np.sin(2 * math.pi * 2.0 * t + ph1)
    p[:, 1] += 0.010 * moving * np.sin(2 * math.pi * 1.0 * t + ph2)
    roll = np.radians(2.5) * moving * np.sin(2 * math.pi * 0.9 * t + ph2)
    pitch = np.radians(2.5) * moving * np.sin(2 * math.pi * 0.7 * t + ph1)
    return t, p, psi, roll, pitch


def crossings(p, gates, lateral_m=1.5):
    """Each gate's crossings by a path, by gate_slam.axis_directions' rule (the gate's plane crossed within lateral_m of its centre, in
    3D): {name: [+1 along its through-axis | -1 against it, ...]}."""
    out = {}
    for name, c, a in gates:
        n = np.array([a[0], a[1], 0.0]) / np.hypot(a[0], a[1])
        rel = p - c
        d = rel @ n
        lat = np.linalg.norm(rel - d[:, None] * n, axis=1)
        i = np.flatnonzero((np.sign(d[:-1]) != np.sign(d[1:])) & (lat[:-1] < lateral_m))
        out[name] = [1 if d[k + 1] > d[k] else -1 for k in i]
    return out


def hidden_by_frames(cam_w, pts, i, gc, gn, gr):
    """Which of pts (gate i's corners, in the world) another gate's frame hides from cam_w. A frame is its border, the band inside the
    outer square and outside the opening, in its mid-plane, with no depth and no stand; an opening hides nothing."""
    o = np.arange(len(gc)) != i
    c, n, r = gc[o], gn[o], gr[o]
    if not len(c):
        return np.zeros(len(pts), bool)
    d = pts - cam_w                                       # (P, 3)
    den = d @ n.T                                         # (P, J)
    num = np.einsum("jk,jk->j", c - cam_w, n)             # (J,)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = num[None, :] / den
        x = cam_w + s[..., None] * d[:, None, :] - c[None]    # (P, J, 3), from each frame's centre
        m = np.maximum(np.abs(np.einsum("pjk,jk->pj", x, r)), np.abs(x[..., 2]))
        hit = (np.abs(den) > 1e-9) & (s > 0.0) & (s < 0.995) & (m <= cm.GATE_OUTER_HALF_M) & (m >= cm.GATE_INNER_HALF_M)
    return hit.any(axis=1)


def write_walk(out, seed=0, camera_text=None, pattern="gates", max_off_axis_deg=None, track=None, occlusion=False):
    """The walk as the CSVs a real one exports to, the course beside them (track.json) and what the walk did (truth.json). Returns the
    truth.

    max_off_axis_deg: a gate seen further than this off its own axis (the angle at the opening's centre between its axis
    and the camera) gives no sighting, as a detector that cannot see an opening edge-on. None (the default): every gate
    in range whose corners are in the picture is seen, however oblique.
    track: the course (tracks.course_map's spec); default PQ1.
    occlusion: a corner behind another gate's frame is not seen (hidden_by_frames). Off by default, so the demo's numbers stand:
    without it every gate is seen through every other."""
    rng = np.random.default_rng(seed)
    dt = 0.005
    tr = load_track(track)
    t, p, psi, roll, pitch = person_walk(seed, dt, pattern, track=track)
    cos_max = math.cos(math.radians(max_off_axis_deg)) if max_off_axis_deg is not None else -1.0
    t = t + 1000.0                                    # a monotonic clock
    r_wb = gs.rz(psi) @ gs.level(roll, pitch)
    v = np.gradient(p, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    f_b = np.einsum("nji,nj->ni", r_wb, a - np.array([0.0, 0.0, gs.G]))
    rdot = np.gradient(r_wb, dt, axis=0)
    om = np.swapaxes(r_wb, 1, 2) @ rdot
    w_b = 0.5 * np.c_[om[:, 2, 1] - om[:, 1, 2], om[:, 0, 2] - om[:, 2, 0], om[:, 1, 0] - om[:, 0, 1]]
    f_m = f_b + rng.normal(0, 0.08, f_b.shape) + np.array([0.02, -0.03, 0.01])
    w_m = w_b + rng.normal(0, math.radians(0.15), w_b.shape) + np.radians([0.2, -0.15, 0.3])

    # what a disarmed Betaflight reports: the gyro corrected by the accelerometer at kP 2.5 (imuCalcKpGain), so a 0.4 s time constant
    gv = -f_b[0] / np.linalg.norm(f_b[0])
    fc = np.zeros((len(t), 3))
    for k in range(len(t)):
        gv = gv - dt * np.cross(w_m[k] - np.radians([0.2, -0.15, 0.3]), gv)
        na = np.linalg.norm(f_m[k])
        if 0.9 * gs.G < na < 1.1 * gs.G:
            gv = gv + dt * 2.5 * (-f_m[k] / na - gv)
        gv /= np.linalg.norm(gv)
        fc[k] = gv
    fc_roll, fc_pitch = np.arctan2(fc[:, 1], fc[:, 2]), np.arcsin(np.clip(-fc[:, 0], -1, 1))

    out = Path(out)
    (out / "csv").mkdir(parents=True, exist_ok=True)
    counts_a = (gs.IMU_AXES @ f_m.T).T / (gs.G / gs.ACC_1G)
    counts_g = (gs.IMU_AXES @ np.degrees(w_m).T).T * gs.GYRO_PER_DPS
    pd.DataFrame(np.c_[t, np.round(counts_a), np.round(counts_g)], columns=["t_sent", "ax", "ay", "az", "gx", "gy", "gz"]).to_csv(out / "csv" / "fc_imu.csv", index=False)
    pd.DataFrame({"t_mono_s": t[::4], "roll_deg": np.degrees(fc_roll[::4]), "pitch_deg": -np.degrees(fc_pitch[::4])}).to_csv(out / "csv" / "fc_attitude.csv", index=False)
    pd.DataFrame({"t_mono_s": t[::20], "alt_m": (-p[::20, 2] + rng.normal(0, 0.04, len(t[::20])) + 0.15 * np.sin(t[::20] / 40.0))}).to_csv(out / "csv" / "fc_altitude.csv", index=False)

    text = CALIB.read_text(encoding="utf-8")
    pd.DataFrame([dict(drone="gollum", calibration_path=str(CALIB), calibration_sha256=cm.Camera.from_json(text).sha256, image_width=1920, tap_width=TAP,
                       detector="V1pV2", calibration_json=text)]).to_csv(out / "csv" / "walk_camera.csv", index=False)

    cam = camera()
    true_rot = cm.ry(cam.tilt_rad + TILT_ERROR) @ cm._CV_TO_MODULE
    file_rot = cam.body_from_cv
    rows = []
    gates = tr["gates"]
    up = np.array([0.0, 0.0, -1.0])
    gc = np.array([c for _, c, _ in gates])
    gn = np.array([[a[0], a[1], 0.0] / np.hypot(a[0], a[1]) for _, _, a in gates])
    gr = np.cross(up, gn)
    n_hidden = 0
    for k in range(0, len(t), int(round(1 / (15.0 * dt)))):
        rt, pos = r_wb[k], p[k]
        cam_w = pos + rt @ cam.offset_body
        fr = len(rows)
        for det, (name, c, ax) in enumerate(gates):
            n = ax if float((cam_w - c) @ ax) > 0.0 else -ax
            n = n.copy()
            n[2] = 0.0
            n /= np.linalg.norm(n)
            up = np.array([0.0, 0.0, -1.0])
            right = np.cross(up, n)
            face = c + cm.GATE_DEPTH_HALF_M * n
            w_pts = face + cm.OBJ_SLOTS[:, 0:1] * right + cm.OBJ_SLOTS[:, 1:2] * up
            b = (w_pts - pos) @ rt
            cv_pts = (b - cam.offset_body) @ true_rot
            if not (np.linalg.norm(c - cam_w) < 18.0):
                continue
            if abs(float((cam_w - c) @ ax)) < cos_max * np.linalg.norm(cam_w - c):
                continue
            front = cv_pts[:, 2] > 0.5
            if occlusion and front.any():
                hid = hidden_by_frames(cam_w, w_pts, det, gc, gn, gr) & front
                n_hidden += int(hid.any())
                front &= ~hid
            uv = np.full((8, 2), np.nan)
            vis = np.zeros(8)
            if front.sum() >= 4:
                proj, _ = cv2.projectPoints(cv_pts[front], np.zeros(3), np.zeros(3), cam.K, cam.dist)
                q = proj.reshape(-1, 2)
                inside = (q[:, 0] > 2) & (q[:, 0] < cam.width - 2) & (q[:, 1] > 2) & (q[:, 1] < cam.height - 2)
                idx = np.flatnonzero(front)[inside]
                uv[idx] = q[inside] + rng.normal(0, SIGMA_PX, (inside.sum(), 2))
                vis[idx] = 2
            if np.count_nonzero(vis) < 4:
                continue
            # the board's own fix: the same pixels through the file's tilt, with the truth's normal as its hint
            sol = cm.solve(cam, uv[vis > 0], cm.OBJ_SLOTS[vis > 0], hint_normal_body=file_rot @ true_rot.T @ (n @ rt), mid_plane=False)
            if sol is None:
                continue
            row = dict(t_cap=t[k], frame=k, det=det, method="v2+pnp", trusted=1, px=sol["pos_body"][0], py=sol["pos_body"][1], pz=sol["pos_body"][2],
                       nx=sol["normal_body"][0], ny=sol["normal_body"][1], nz=sol["normal_body"][2], reproj_px=sol["reproj_px"], area_px=1e4, opening_center=0)
            for i in range(8):
                row[f"u{i}"], row[f"v{i}"], row[f"vis{i}"] = uv[i, 0], uv[i, 1], vis[i]
            for i in range(4):
                row[f"c{i}u"], row[f"c{i}v"] = np.nan, np.nan
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / "csv" / "walk_sight.csv", index=False)
    (out / "track.json").write_text(json.dumps(tr["map"], indent=1) + "\n", encoding="utf-8")
    cross = crossings(p, gates)
    truth = dict(track=tr["name"], course=tr["map"].get("course"), pattern=pattern, seed=seed, max_off_axis_deg=max_off_axis_deg,
                 occlusion=bool(occlusion), camera_tilt_error_deg=math.degrees(TILT_ERROR), sigma_px=SIGMA_PX,
                 start_ned=p[0].round(4).tolist(), duration_s=round(float(t[-1] - t[0]), 1),
                 path_length_m=round(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), 1),
                 sightings=len(rows), frames_with_a_corner_hidden=n_hidden,
                 gates=[dict(name=name, opening_centre_ned=c.round(4).tolist(), through_axis_ned=a.round(6).tolist(),
                             crossings=cross[name], walked_through=bool(cross[name]) and sum(cross[name]) != 0,
                             sightings=int(sum(1 for r in rows if r["det"] == k)))
                        for k, (name, c, a) in enumerate(gates)])
    (out / "truth.json").write_text(json.dumps(truth, indent=1) + "\n", encoding="utf-8")
    return dict(t=t, p=p, roll=roll, pitch=pitch, fc_roll=fc_roll, fc_pitch=fc_pitch, gates=gates, r_wb=r_wb, walk=truth)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="a synthetic walk's run folder, read by gate_slam.py --walk")
    ap.add_argument("out", help="the run folder to write")
    ap.add_argument("--pattern", default="gates", choices=PATTERNS,
                    help="gates: stop before each gate and walk through it (the default); open: stop before and behind each "
                         "gate and turn on the spot, never through one; full: before, through, behind facing back, the turn on "
                         "the spot, and back to the first gate at the end; middle: only turn on the spot in the course's middle")
    ap.add_argument("--max-off-axis", type=float, default=None, metavar="DEG",
                    help="no sighting of a gate seen more than DEG off its axis (default: no limit)")
    ap.add_argument("--track", default=None, metavar="TRACK",
                    help="the course: a tools/slam/tracks.py name (oval, slalom, lanes, figure8, stacks, big, tight), random:SEED, "
                         "pq1, or a course map file (default: PQ1's)")
    ap.add_argument("--occlusion", action="store_true", help="a gate corner behind another gate's frame is not seen (default: seen)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    w = write_walk(a.out, seed=a.seed, pattern=a.pattern, max_off_axis_deg=a.max_off_axis, track=a.track, occlusion=a.occlusion)["walk"]
    print(f"{a.out}: {w['track']}, {len(w['gates'])} openings, {w['duration_s']:.0f} s, {w['path_length_m']:.0f} m, {w['sightings']} sightings")
