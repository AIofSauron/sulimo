"""PQ1 gate 9 as ONE rigid object: the two directly stacked frames solved together.

PQ1's gate 9 is two 2.69875 m frames stacked with nothing between them, openings 2.69875 m apart in
height (9b at 1.394 m, 9t at 4.093 m), one plane, one set of posts (course_map_pq1.json: 9b and 9t
share their N/E and their axes are opposite). Every detector path treats the two halves as two
gates. Each half is often partly visible, and a single-frame fit of a partly seen frame is
ill-conditioned (diagnostics/2026-10-16_sim_against_0185_at_pq1_settings, section 13: the partial
fit's own vertical comes from two near-parallel edges, 5-18 % of range per degree at 5-6 m). This
module is the positive counterpart: when corners of BOTH frames are seen, one pose from all of them.

THE MODEL (stack frame: origin at the centre of 9b's opening, x right, y UP, z toward the camera;
gate_corners_v2's own frame, `_obj_square`):

    frame b  (centre (0, 0))        8 slots: inner TL TR BR BL, outer TL TR BR BL
    frame t  (centre (0, OUTER))    the same
    16 slot points, 14 distinct 3-D points: b's outer TL, TR are t's outer BL, BR. Those two are the
    INTERFACE points (ids 4 and 5), the ends of the shared bar's centre line. They are a point on a
    straight outer side edge, which is why a single-frame detector can only DERIVE them (src8
    'derived*') and never measure them; a detector that finds the top frame's lower outer corners
    has measured them, and a measured one is a real constraint on b.

INPUT. `CornerSet`: one detector candidate's uv8 (8x2 DISTORTED tap pixels, NaN absent), vis8, src8
(gate_corners_v2's), from any source: V1pV2 / V3 v2 candidates (rejected ones too), the learned
net's instances (gate_net.gate_corners). A corner whose src8 is 'derived*' is NOT a measurement and
is dropped. Corners from two candidates are assigned to the frames by the vertical order in the
image against the gravity direction (`down_cv`; none: the camera's own y), and BOTH assignments are
solved: the swapped one puts the model upside down and fails the up test, or fits worse
(`StackFit.alt_cost`, `ambiguous`).

THE SOLVE. Pinhole model on undistorted pixels. Seeds: both IPPE solutions of the planar point set.
Refine: Levenberg-Marquardt over (rotation, translation), Huber weights, per-point sigma from the
corner's source (`sigma_px`), then up to `max_drop` outlier removals. Covariance: (J^T W J)^-1 over
the inliers, inflated by the reduced chi-square when that is above 1. Everything is plain float64
loops over <= 14 points so native/detector_v2/stack_rigid.cpp reproduces it.

NOTHING HERE KEEPS STATE: no module globals are mutated; every function takes its configuration.
"""
import dataclasses
import math

import numpy as np

OUTER_M = 2.69875
INNER_M = 1.4986

# model point ids (module docstring): b inner 0-3, b outer 4-7 (TL TR BR BL), t inner 8-11, t outer
# TL 12, TR 13; t outer BR is id 5 and t outer BL is id 4 (the interface).
INTERFACE_IDS = (4, 5)
N_IDS = 14


def _square(size):
    h = size / 2.0
    return [(-h, +h), (+h, +h), (+h, -h), (-h, -h)]          # TL TR BR BL, +y up


def build_model(inner_m=INNER_M, outer_m=OUTER_M):
    """(pts (14,3), slot_id {'b': (8,), 't': (8,)}): the stack's distinct points and, per frame, the
    point id of each of v2's eight slots."""
    pts, slot_id = [], {}
    for f, cy in (("b", 0.0), ("t", outer_m)):
        ids = []
        for size in (inner_m, outer_m):
            for x, y in _square(size):
                p = (round(x, 9), round(y + cy, 9))
                for k, q in enumerate(pts):
                    if abs(q[0] - p[0]) < 1e-7 and abs(q[1] - p[1]) < 1e-7:
                        ids.append(k)
                        break
                else:
                    pts.append(p)
                    ids.append(len(pts) - 1)
        slot_id[f] = tuple(ids)
    arr = np.zeros((len(pts), 3))
    arr[:, :2] = np.array(pts)
    return arr, slot_id


MODEL_PTS, SLOT_ID = build_model()
assert MODEL_PTS.shape[0] == N_IDS, MODEL_PTS.shape


@dataclasses.dataclass(frozen=True)
class StackConfig:
    sigma_quad: float = 1.0          # px, a corner src8 'quad*' (the refined intersection of fitted edges)
    sigma_line: float = 1.5          # px, 'line*'
    sigma_net: float = 1.5           # px, the learned net's corner
    sigma_other: float = 2.0         # px, any other measured corner
    unconfirmed_scale: float = 1.5   # vis8 == 1 widens sigma by this
    huber_px: float = 2.0            # Huber knee, in sigmas
    outlier_sigma: float = 3.5       # a point past this many sigmas is dropped (one at a time)
    max_drop: int = 3
    min_distinct: int = 5            # distinct model points the fit must keep
    min_per_set: int = 2             # measured corners each candidate must keep (a JOINT solve)
    iters: int = 60
    max_rms_px: float = 1.6          # accept: RMS over the inliers
    max_max_px: float = 4.0          # accept: the worst inlier
    max_range_sigma_frac: float = 0.08   # accept: 1-sigma range / range from the covariance
    tilt_max: float = 0.45           # |normal . down| (the detector's _MAX_GATE_NORMAL_TILT_Z)
    up_cos_min: float = 0.5          # the stack's up vs the world's up
    ambiguity_ratio: float = 1.5     # the swapped hypothesis within this cost ratio of the best: ambiguous
    x_overlap_min: float = 0.5       # candidates pair only when their boxes share this much of the narrower width
    dedup_px: float = 2.5            # two candidates' corners this close are one measurement
    gate_px_fixed: tuple = (6.0, 4.0, 2.5)    # assignment radius per pass: this plus gate_frac of the stack's apparent size
    gate_frac: tuple = (0.08, 0.04, 0.02)
    pair_iou_max: float = 0.6        # two candidates whose boxes overlap more than this are one frame seen twice: no pair seed
    max_sets: int = 6                # the stage solves at most this many candidates (select_sets)


@dataclasses.dataclass
class CornerSet:
    """One candidate's corners (a GateCorners, or a net instance). uv8 is in DISTORTED pixels of the
    frame the camera model describes."""
    uv8: np.ndarray
    vis8: np.ndarray
    src8: tuple
    bbox: tuple = (0.0, 0.0, 0.0, 0.0)
    tag: str = ""


@dataclasses.dataclass
class StackFit:
    ok: bool = False
    reason: str = ""
    rvec: np.ndarray = None          # stack frame -> camera (OpenCV)
    tvec: np.ndarray = None
    R: np.ndarray = None
    cov6: np.ndarray = None          # [rotation (camera axes, left perturbation), translation], inflated
    rms_px: float = math.nan
    max_px: float = math.nan
    n_obs: int = 0
    n_used: int = 0
    n_distinct: int = 0
    used_ids: tuple = ()
    chi2_scale: float = 1.0
    cost: float = math.inf           # robust cost / dof
    alt_cost: float = math.inf       # the swapped hypothesis
    ambiguous: bool = False
    bottom: int = -1                 # index (into the CornerSets given) of the candidate taken as frame b
    top: int = -1
    anchor: str = "b"                # which opening the sighting is centred on
    up_cos: float = math.nan
    tilt: float = math.nan
    resid: np.ndarray = None         # per observation, px (NaN for dropped)
    obs_ids: np.ndarray = None
    obs_set: np.ndarray = None
    n_sets_used: int = 0             # candidates that kept >= min_per_set inlier corners
    n_relabelled: int = 0            # inliers whose model id is neither of their candidate's own labels

    # -- derived quantities -------------------------------------------------------------------
    def centre_cam(self, frame):
        c = np.array([0.0, OUTER_M if frame == "t" else 0.0, 0.0])
        return self.R @ c + self.tvec

    def range_sigma(self, frame="b"):
        """1-sigma of |centre| (m) from the covariance."""
        a, jac = self._centre_jac(frame)
        u = a / max(np.linalg.norm(a), 1e-12)
        s = jac @ self.cov6 @ jac.T
        return float(math.sqrt(max(u @ s @ u, 0.0)))

    def _centre_jac(self, frame):
        c = np.array([0.0, OUTER_M if frame == "t" else 0.0, 0.0])
        rc = self.R @ c
        return rc + self.tvec, np.hstack([-_skew(rc), np.eye(3)])

    def centre_cov(self, frame):
        _, jac = self._centre_jac(frame)
        return jac @ self.cov6 @ jac.T

    def normal_cam(self):
        return self.R[:, 2].copy()

    def normal_sigma_rad(self):
        n = self.R[:, 2]
        s = _skew(n)
        c = s @ self.cov6[:3, :3] @ s.T
        return float(math.sqrt(max(np.trace(c) / 2.0, 0.0)))

    def camera_in_stack(self):
        """The camera's position in the stack frame and its 3x3 covariance (x right, y up, z out)."""
        c = -self.R.T @ self.tvec
        jac = np.hstack([-self.R.T @ _skew(self.tvec), -self.R.T])
        return c, jac @ self.cov6 @ jac.T


# ======================================================================== small linear algebra ==
def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def rodrigues(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + _skew(w)
    k = np.asarray(w, float) / th
    kk = _skew(k)
    return np.eye(3) + math.sin(th) * kk + (1.0 - math.cos(th)) * (kk @ kk)


def rvec_of(R):
    """The rotation vector of R (the inverse of rodrigues)."""
    c = (np.trace(R) - 1.0) / 2.0
    c = max(-1.0, min(1.0, c))
    th = math.acos(c)
    if th < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    if math.pi - th < 1e-6:
        a = (R + np.eye(3)) / 2.0
        k = np.sqrt(np.maximum(np.diag(a), 0.0))
        i = int(np.argmax(k))
        k[i] = max(k[i], 1e-12)
        for j in range(3):
            if j != i:
                k[j] = math.copysign(k[j], a[i, j])
        return th * k / np.linalg.norm(k)
    return th / (2.0 * math.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


# ======================================================================== observations ==========
def corner_sigma(src, vis, cfg):
    """The 1-sigma (px) of one measured corner, or None for a corner that is not a measurement."""
    s = str(src or "")
    if s.startswith("derived") or s in ("", "none"):
        return None
    if s.startswith("quad"):
        sg = cfg.sigma_quad
    elif s.startswith("line"):
        sg = cfg.sigma_line
    elif s.startswith("net"):
        sg = cfg.sigma_net
    else:
        sg = cfg.sigma_other
    return sg * (cfg.unconfirmed_scale if int(vis) == 1 else 1.0)


def observations(sets, roles, cfg):
    """Observation arrays from CornerSets taken as frames `roles` ('b' or 't', one per set).
    Returns (ids (n,), uv (n,2) DISTORTED px, sigma (n,), set_index (n,))."""
    ids, uv, sg, si = [], [], [], []
    for k, (cs, role) in enumerate(zip(sets, roles)):
        u8 = np.asarray(cs.uv8, float).reshape(8, 2)
        for s in range(8):
            if not (math.isfinite(u8[s, 0]) and math.isfinite(u8[s, 1])):
                continue
            sig = corner_sigma(cs.src8[s], cs.vis8[s], cfg)
            if sig is None:
                continue
            ids.append(SLOT_ID[role][s])
            uv.append(u8[s])
            sg.append(sig)
            si.append(k)
    return (np.array(ids, int), np.array(uv, float).reshape(-1, 2), np.array(sg, float), np.array(si, int))


def undistort(uv, K, dist):
    """DISTORTED pixels -> the ideal pinhole's pixels, same K (gate_corners_v2._Cam.undistort)."""
    import cv2
    p = np.asarray(uv, float).reshape(-1, 2)
    if dist is None or not np.any(dist) or len(p) == 0:
        return p.copy()
    d = np.asarray(dist, float).reshape(1, -1)
    out = cv2.undistortPoints(p.reshape(-1, 1, 2), np.asarray(K, float), d, P=np.asarray(K, float))
    return out.reshape(-1, 2)


# ======================================================================== the least squares =====
def _project(P, R, t, K):
    pc = P @ R.T + t
    z = pc[:, 2]
    return np.stack([K[0, 0] * pc[:, 0] / z + K[0, 2], K[1, 1] * pc[:, 1] / z + K[1, 2]], axis=1), pc


def _residuals(P, uv, R, t, K):
    pr, pc = _project(P, R, t, K)
    return pr - uv, pc


def _jacobian(P, R, t, K):
    """d(projection)/d[rotation (left, camera axes), translation]: (2n, 6)."""
    rp = P @ R.T
    pc = rp + t
    n = len(P)
    jac = np.zeros((2 * n, 6))
    fx, fy = K[0, 0], K[1, 1]
    for i in range(n):
        x, y, z = pc[i]
        jp = np.array([[fx / z, 0.0, -fx * x / (z * z)], [0.0, fy / z, -fy * y / (z * z)]])
        jac[2 * i:2 * i + 2, :3] = -jp @ _skew(rp[i])
        jac[2 * i:2 * i + 2, 3:] = jp
    return jac


def _huber_weights(e, k):
    return np.where(e <= k, 1.0, k / np.maximum(e, 1e-12))


def _robust_cost(e, k):
    return float(np.sum(np.where(e <= k, 0.5 * e * e, k * (e - 0.5 * k))))


def refine(P, uv, sig, R0, t0, K, cfg):
    """Huber-weighted Levenberg-Marquardt from (R0, t0). Returns (R, t, robust cost, ok)."""
    R, t = R0.copy(), t0.copy()
    lam = 1e-3
    r, pc = _residuals(P, uv, R, t, K)
    if np.any(pc[:, 2] <= 1e-3):
        return R, t, math.inf, False
    e = np.linalg.norm(r, axis=1) / sig
    cost = _robust_cost(e, cfg.huber_px)
    for _ in range(cfg.iters):
        jac = _jacobian(P, R, t, K)
        w = _huber_weights(e, cfg.huber_px) / (sig * sig)
        wr = np.repeat(w, 2)
        h = jac.T @ (jac * wr[:, None])
        g = jac.T @ (wr * r.reshape(-1))
        step = None
        for _try in range(12):
            a = h + lam * np.diag(np.maximum(np.diag(h), 1e-9))
            try:
                d = -np.linalg.solve(a, g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            Rn = rodrigues(d[:3]) @ R
            tn = t + d[3:]
            rn, pcn = _residuals(P, uv, Rn, tn, K)
            if np.all(pcn[:, 2] > 1e-3):
                en = np.linalg.norm(rn, axis=1) / sig
                cn = _robust_cost(en, cfg.huber_px)
                if cn <= cost:
                    step = (Rn, tn, rn, en, cn, d)
                    break
            lam *= 10.0
        if step is None:
            break
        R, t, r, e, cn, d = step
        lam = max(lam / 10.0, 1e-9)
        done = abs(cost - cn) <= 1e-12 * max(1.0, cost) and float(np.linalg.norm(d)) < 1e-9
        cost = cn
        if done or float(np.linalg.norm(d)) < 1e-10:
            break
    return R, t, cost, True


def _seeds(P, uv, K):
    """The IPPE solutions of the planar point set (duplicates averaged)."""
    import cv2
    ids_unique = []
    key = {}
    for i in range(len(P)):
        k = (round(P[i, 0], 6), round(P[i, 1], 6))
        if k not in key:
            key[k] = len(ids_unique)
            ids_unique.append([])
        ids_unique[key[k]].append(i)
    obj = np.array([P[g[0]] for g in ids_unique], float)
    img = np.array([uv[g].mean(axis=0) for g in ids_unique], float)
    out = []
    if len(obj) < 4:
        return out
    # IPPE's two twins, and SQPNP as well: IPPE returns NaN at the exactly fronto-parallel view
    # (gate_corners_v2 D-38), which a head-on approach to the stack reaches.
    for flag in (cv2.SOLVEPNP_IPPE, cv2.SOLVEPNP_SQPNP):
        try:
            n, rvs, tvs, _ = cv2.solvePnPGeneric(obj.reshape(-1, 1, 3), img.reshape(-1, 1, 2), np.asarray(K, float),
                                                 None, flags=flag)
        except cv2.error:
            continue
        for rv, tv in zip(rvs, tvs):
            rv = np.asarray(rv, float).reshape(3)
            tv = np.asarray(tv, float).reshape(3)
            if not (np.all(np.isfinite(rv)) and np.all(np.isfinite(tv))) or tv[2] <= 0.0:
                continue
            R, _ = cv2.Rodrigues(rv.reshape(3, 1))
            out.append((R, tv))
    return out


def _covariance(P, sig, R, t, K):
    jac = _jacobian(P, R, t, K)
    wr = np.repeat(1.0 / (sig * sig), 2)
    h = jac.T @ (jac * wr[:, None])
    try:
        return np.linalg.inv(h)
    except np.linalg.LinAlgError:
        return np.full((6, 6), math.inf)


def _down(down_cv):
    d = np.array([0.0, 1.0, 0.0]) if down_cv is None else np.asarray(down_cv, float)
    return d / max(np.linalg.norm(d), 1e-12)


def _up_ok(R, down_cv, cfg):
    d = _down(down_cv)
    return float(R[:, 1] @ (-d)) >= cfg.up_cos_min


# ======================================================================== the pool ===============
@dataclasses.dataclass
class Pool:
    """Every measured corner of every candidate, undistorted, de-duplicated. `label_b[i]` / `label_t[i]`: the
    model id the corner's OWN candidate label gives it if that candidate is frame b / frame t. The labels
    only seed a hypothesis; the fit assigns by geometry."""
    uv: np.ndarray
    sig: np.ndarray
    set_idx: np.ndarray
    label_b: np.ndarray
    label_t: np.ndarray
    n_sets: int


def build_pool(sets, K, dist, cfg):
    pts, sig, si, lb, lt = [], [], [], [], []
    raw = []
    for k, cs in enumerate(sets):
        u8 = np.asarray(cs.uv8, float).reshape(8, 2)
        for s in range(8):
            if not (math.isfinite(u8[s, 0]) and math.isfinite(u8[s, 1])):
                continue
            sg = corner_sigma(cs.src8[s], cs.vis8[s], cfg)
            if sg is None:
                continue
            raw.append((k, s, u8[s], sg))
    if not raw:
        return Pool(np.zeros((0, 2)), np.zeros(0), np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), len(sets))
    und = undistort(np.array([r[2] for r in raw]), K, dist)
    for (k, s, _u, sg), u in zip(raw, und):
        dup = -1
        for i in range(len(pts)):
            if si[i] != k and math.hypot(pts[i][0] - u[0], pts[i][1] - u[1]) < cfg.dedup_px:
                dup = i
                break
        if dup >= 0:
            if sg < sig[dup]:                  # the same corner twice: keep the better measured one
                pts[dup], sig[dup], si[dup] = u, sg, k
                lb[dup], lt[dup] = SLOT_ID["b"][s], SLOT_ID["t"][s]
            continue
        pts.append(u)
        sig.append(sg)
        si.append(k)
        lb.append(SLOT_ID["b"][s])
        lt.append(SLOT_ID["t"][s])
    return Pool(np.array(pts), np.array(sig), np.array(si, int), np.array(lb, int), np.array(lt, int), len(sets))


def _gate_px(R, t, K, level, cfg):
    """The assignment radius at iteration `level` (0 widest): a fixed part and a share of the stack's apparent size."""
    s = K[0, 0] * OUTER_M / max(float(np.linalg.norm(t)), 0.5)
    return cfg.gate_px_fixed[level] + cfg.gate_frac[level] * s


def assign_by_geometry(pool, R, t, K, gate):
    """pool index -> model id (or -1): each corner takes the nearest model point inside `gate` px; a model
    id keeps only its nearest corner."""
    pr, pc = _project(MODEL_PTS, R, t, K)
    n = len(pool.uv)
    best = np.full(n, -1)
    bd = np.full(n, math.inf)
    for i in range(n):
        d = np.hypot(pr[:, 0] - pool.uv[i, 0], pr[:, 1] - pool.uv[i, 1])
        d[pc[:, 2] <= 0.2] = math.inf
        j = int(np.argmin(d))
        if d[j] <= gate:
            best[i], bd[i] = j, d[j]
    for j in range(N_IDS):
        who = np.nonzero(best == j)[0]
        if len(who) > 1:
            keep = who[int(np.argmin(bd[who]))]
            for i in who:
                if i != keep:
                    best[i] = -1
    return best


def _collinear(ids):
    p = MODEL_PTS[sorted(set(int(i) for i in ids))][:, :2]
    if len(p) < 3:
        return True
    return np.linalg.matrix_rank(p - p.mean(axis=0), tol=1e-6) < 2


def _fit_ids(ids, uv, sig, K, down_cv, cfg, start=None):
    """Seeds (IPPE twins, SQPNP, or a warm start) refined; the best that passes the up test. (R, t, cost) / None."""
    P = MODEL_PTS[ids]
    seeds = [start] if start is not None else _seeds(P, uv, K)
    cands = []
    for R0, t0 in seeds:
        R, t, cost, ok = refine(P, uv, sig, R0, t0, K, cfg)
        if ok and math.isfinite(cost):
            cands.append((cost, R, t))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0])
    for c in cands:
        if _up_ok(c[1], down_cv, cfg):
            return c[1], c[2], c[0]
    return cands[0][1], cands[0][2], cands[0][0]


def _columns_overlap(a, b, cfg):
    ax1, _ay1, ax2, _ay2 = (float(v) for v in a.bbox)
    bx1, _by1, bx2, _by2 = (float(v) for v in b.bbox)
    return min(ax2, bx2) - max(ax1, bx1) > cfg.x_overlap_min * min(ax2 - ax1, bx2 - bx1)


def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


def _seed_poses(pool, K, down_cv, cfg, sets):
    """Pose seeds from the candidates' own labels: each candidate alone as frame b or t, and each pair of
    candidates (column-overlapping boxes) as (b, t) and (t, b)."""
    seeds = []
    members = {k: np.nonzero(pool.set_idx == k)[0] for k in range(pool.n_sets)}
    for k, m in members.items():
        for lab in (pool.label_b, pool.label_t):
            if len(set(lab[m].tolist())) >= 4 and not _collinear(lab[m]):
                f = _fit_ids(lab[m], pool.uv[m], pool.sig[m], K, down_cv, cfg)
                if f is not None:
                    seeds.append((f[0], f[1]))
    for a in range(pool.n_sets):
        for b in range(a + 1, pool.n_sets):
            if len(members[a]) < 2 or len(members[b]) < 2 or not _columns_overlap(sets[a], sets[b], cfg):
                continue
            if _box_iou(sets[a].bbox, sets[b].bbox) > cfg.pair_iou_max:
                continue
            for la, lb in ((pool.label_b, pool.label_t), (pool.label_t, pool.label_b)):
                m = np.concatenate([members[a], members[b]])
                lab = np.concatenate([la[members[a]], lb[members[b]]])
                if len(set(lab.tolist())) >= 5 and not _collinear(lab):
                    f = _fit_ids(lab, pool.uv[m], pool.sig[m], K, down_cv, cfg)
                    if f is not None:
                        seeds.append((f[0], f[1]))
    return seeds


def fit_stack(sets, K, dist, down_cv, cfg):
    """The stack's pose from the corners of `sets` (CornerSets), or a StackFit with ok False and the reason.

    Assignment is by geometry: the candidates' labels seed hypotheses only (a candidate's own slot labels are
    wrong whenever its blob is clipped or merged: 0185 f2890's top sliver names the corners where its hole's
    lower edge meets the outer sides as its outer BL and BR, 55 px from where those would be). Per seed pose the
    corners are assigned to the nearest model points inside a shrinking radius and refit; the hypothesis with
    the most inliers (then the lowest cost) wins. `alt_cost` is the best hypothesis that disagrees with it
    (the swapped frame order, the other IPPE twin)."""
    pool = build_pool(sets, K, dist, cfg)
    fail = StackFit(n_obs=int(len(pool.uv)))
    if len(pool.uv) < cfg.min_distinct:
        fail.reason = "corners: %d" % len(pool.uv)
        return fail
    seeds = _seed_poses(pool, K, down_cv, cfg, sets)
    if not seeds:
        fail.reason = "no seed"
        return fail
    # seeds that are the same pose (within 1 % in translation and 0.02 rad) would run the same hypothesis again
    uniq = []
    for R, t in seeds:
        if all(np.linalg.norm(t - t2) > 0.01 * np.linalg.norm(t2) or float(np.linalg.norm(rvec_of(R @ R2.T))) > 0.02
               for R2, t2 in uniq):
            uniq.append((R, t))
    seeds = uniq
    results = []
    last = len(cfg.gate_frac) - 1
    for R, t in seeds:
        ok = True
        for level in range(len(cfg.gate_frac)):
            a = assign_by_geometry(pool, R, t, K, _gate_px(R, t, K, level, cfg))
            sel = np.nonzero(a >= 0)[0]
            if len(set(a[sel].tolist())) < cfg.min_distinct or _collinear(a[sel]):
                ok = False
                break
            f = _fit_ids(a[sel], pool.uv[sel], pool.sig[sel], K, down_cv, cfg, start=(R, t))
            if f is None:
                ok = False
                break
            R, t = f[0], f[1]
        if not ok:
            continue
        a = assign_by_geometry(pool, R, t, K, _gate_px(R, t, K, last, cfg))
        sel = np.nonzero(a >= 0)[0]
        r, _ = _residuals(MODEL_PTS[a[sel]], pool.uv[sel], R, t, K)
        e = np.linalg.norm(r, axis=1) / pool.sig[sel]
        sel = sel[e <= cfg.outlier_sigma]
        if len(set(a[sel].tolist())) < cfg.min_distinct or _collinear(a[sel]):
            continue
        f = _fit_ids(a[sel], pool.uv[sel], pool.sig[sel], K, down_cv, cfg, start=(R, t))
        if f is None:
            continue
        results.append((int(len(sel)), f[2] / max(2 * len(sel) - 6, 1), f[0], f[1], a, sel))
    if not results:
        fail.reason = "no hypothesis kept %d distinct corners" % cfg.min_distinct
        return fail
    # costs equal to 1e-9 are a tie (a lone candidate read as frame b or as frame t is the same geometry): the seed
    # order decides, as the C++ does, not the last bits of a float
    results.sort(key=lambda x: (-x[0], round(x[1], 9)))
    n_in, cost, R, t, a, sel = results[0]
    fit = _finalise(pool, a, sel, R, t, K, down_cv, cfg)
    alt = None
    for r2 in results[1:]:
        if (np.linalg.norm(r2[3] - t) > 0.05 * np.linalg.norm(t)
                or float(np.linalg.norm(rvec_of(r2[2] @ R.T))) > 0.1):
            alt = r2
            break
    fit.alt_cost = math.inf if alt is None else alt[1]
    fit.ambiguous = bool(alt is not None and alt[0] >= n_in and alt[1] < cfg.ambiguity_ratio * max(cost, 1e-9)
                         and _up_ok(alt[2], down_cv, cfg))
    return fit


def _finalise(pool, a, sel, R, t, K, down_cv, cfg):
    fit = StackFit(n_obs=int(len(pool.uv)))
    ids = a[sel]
    P = MODEL_PTS[ids]
    r, _ = _residuals(P, pool.uv[sel], R, t, K)
    px = np.linalg.norm(r, axis=1)
    sg = pool.sig[sel]
    fit.R, fit.tvec, fit.rvec = R, t, rvec_of(R)
    fit.used_ids = tuple(sorted(set(int(i) for i in ids)))
    fit.n_used, fit.n_distinct = int(len(sel)), len(fit.used_ids)
    fit.rms_px, fit.max_px = float(math.sqrt(np.mean(px ** 2))), float(px.max())
    dof = max(2 * len(sel) - 6, 1)
    chi2 = float(np.sum((px / sg) ** 2))
    fit.chi2_scale = max(1.0, chi2 / dof) if 2 * len(sel) > 6 else 1.0
    fit.cost = float(_robust_cost(px / sg, cfg.huber_px) / dof)
    fit.cov6 = _covariance(P, sg, R, t, K) * fit.chi2_scale
    fit.obs_ids, fit.obs_set = ids.copy(), pool.set_idx[sel].copy()
    fit.resid = px
    fit.n_relabelled = int(np.sum((ids != pool.label_b[sel]) & (ids != pool.label_t[sel])))
    down = _down(down_cv)
    fit.up_cos, fit.tilt = float(R[:, 1] @ (-down)), float(abs(R[:, 2] @ down))
    per = {}
    for s in fit.obs_set.tolist():
        per[s] = per.get(s, 0) + 1
    fit.n_sets_used = int(sum(1 for v in per.values() if v >= cfg.min_per_set))
    fit.ok = True
    return fit


def accept(fit, cfg):
    """(ok, reason): the publish bars on a joint fit (the fit's own validity is fit.ok)."""
    if not fit.ok:
        return False, fit.reason or "no fit"
    if fit.n_sets_used < 2:
        return False, "one candidate's corners only"
    if fit.up_cos < cfg.up_cos_min:
        return False, "up %.2f" % fit.up_cos
    if fit.ambiguous:
        return False, "ambiguous hypotheses"
    if fit.rms_px > cfg.max_rms_px:
        return False, "rms %.2f" % fit.rms_px
    if fit.max_px > cfg.max_max_px:
        return False, "max %.2f" % fit.max_px
    if fit.tilt > cfg.tilt_max:
        return False, "tilt %.2f" % fit.tilt
    rng = float(np.linalg.norm(fit.centre_cam("b")))
    rs = fit.range_sigma("b")
    if not rs <= cfg.max_range_sigma_frac * rng:
        return False, "range sigma %.0f%%" % (100.0 * rs / max(rng, 1e-9))
    return True, "ok"


def choose_anchor(fit):
    """The opening nearer the camera: the sighting is centred on it."""
    rb = float(np.linalg.norm(fit.centre_cam("b")))
    rt = float(np.linalg.norm(fit.centre_cam("t")))
    return "b" if rb <= rt else "t"


def select_sets(sets, cfg):
    """Indices (original order) of at most `cfg.max_sets` candidates worth solving, chosen greedily: each round the
    candidate that adds the most MEASURED corners not already covered (within `dedup_px`, in distorted pixels) by the
    ones taken, ties by its own corner count, then the earlier. A few-corner top-frame candidate is therefore not
    crowded out by nested duplicates of the bottom frame; the cost of a solve grows with the pairs of candidates."""
    if len(sets) <= cfg.max_sets:
        return list(range(len(sets)))
    pts = []
    for cs in sets:
        u8 = np.asarray(cs.uv8, float).reshape(8, 2)
        pts.append([u8[s] for s in range(8) if math.isfinite(u8[s, 0]) and math.isfinite(u8[s, 1])
                    and corner_sigma(cs.src8[s], cs.vis8[s], cfg) is not None])
    chosen, covered = [], []
    while len(chosen) < cfg.max_sets:
        best, best_key = -1, None
        for k in range(len(sets)):
            if k in chosen:
                continue
            new = sum(1 for p in pts[k] if all(math.hypot(p[0] - c[0], p[1] - c[1]) >= cfg.dedup_px for c in covered))
            key = (new, len(pts[k]), -k)
            if best_key is None or key > best_key:
                best, best_key = k, key
        if best < 0 or best_key[0] == 0:
            break
        chosen.append(best)
        covered += pts[best]
    return sorted(chosen)


def find_stack(sets, K, dist, down_cv, cfg):
    """(fit, reason): the accepted joint fit of this frame's candidates, or the fit with the reason it failed."""
    if len(sets) < 2:
        f = StackFit(reason="candidates: %d" % len(sets))
        return f, f.reason
    fit = fit_stack(sets, K, dist, down_cv, cfg)
    ok, why = accept(fit, cfg)
    if ok:
        fit.anchor = choose_anchor(fit)
    return fit, why
