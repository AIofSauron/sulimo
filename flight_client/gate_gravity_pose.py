"""DET_V3_GRAVITY_POSE: the gate's pose from THREE OR MORE of its corners and the world's vertical.

WHAT IT IS FOR. `gate_corners_v2.extract_corners` fits a pose to four or more corners; a gate clipped by the picture's
border usually keeps three (two on the open side plus the corners the cut spared), and then there is "pose: 3 corner(s)
< 4 -> no pose", a bearing-only sighting, and no ranged fix on a gate that is close and large in the picture
(tools/replay/v3_failure_mining.py: 'clipped_4plus' and 'clipped_2_3_corners' are 29 % and 11 % of the frames on the
rendered racing line where no gate delivered a ranged fix; 341 of the 572 nearest-gate failures in 'clipped_4plus' had
three or more correctly placed corners in some published or candidate row).

WHY THREE CORNERS ARE ENOUGH HERE. A race gate stands on its stand: its plane is vertical, so its pose has FOUR
unknowns (the heading about the vertical and the three translations), not six, once the camera's attitude gives the
vertical. Each corner gives two equations, so two corners fix the pose up to a two-fold ambiguity and three leave TWO
redundant equations, a residual to judge the fit by (the minimal solvers of Kukelova, Bujnak, Pajdla, "Closed-form
solutions to the minimal absolute pose problems with known vertical direction", ACCV 2010; Sweeney, Flynn, Nuernberger, Turk, Hollerer, "Efficient
computation of absolute pose for gravity-aware augmented reality", ISMAR 2015; the same constraint is
what a gravity-aligned PnP in visual-inertial odometry uses). It needs the frame's `gate_upright.Upright`
(--gate-upright level); with none the arm does nothing.

THE SOLVER (variable projection). The gate's frame is the object frame of `gate_corners_v2._obj_gate8` (X right, Y up,
Z toward the camera), its Y axis is the world's up in the camera frame, `up`, and its X axis is a unit vector at angle
psi in the plane perpendicular to `up`, so R(psi) = [X, up, X x up]. For a fixed psi the translation is the linear
least-squares solution of "each rotated corner lies on its viewing ray" (3 x 3 normal equations), and the objective is
the sum of the squared sines of the angles between each corner's direction and its ray. psi is scanned in `N_SCAN`
steps over the circle, the best step refined by a golden-section search, the second-best local minimum kept for the
ambiguity test, and the winner judged on the REPROJECTION in the real (distorted) pixels. Plain float arithmetic in a
fixed order, no numpy in the solve: native/detector_v2/corners_pose.cpp `gravity_pose` does the same sums in the same
order, so the two give the same numbers.

WHAT IS REFUSED (None): fewer than three corners; three corners on one line of the model; a corner behind the camera;
the two best minima within `AMBIG_RATIO` of each other (the two-fold ambiguity); and, by the caller, a fit past its
reprojection bar or facing away.
"""
import math

import numpy as np

N_SCAN = 180                 # psi steps over 2 pi (2 deg)
GOLDEN_ITERS = 40
AMBIG_RATIO = 2.0            # a second minimum under this multiple of the best one makes the fit ambiguous
AMBIG_SEP_RAD = math.radians(10.0)
COLLINEAR_TOL = 1e-3         # smallest singular value of the centred model points, in units of the model's size


def _norm3(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _solve3(A, b):
    """x with A x = b for a 3 x 3 (list of rows), Cramer's rule in a fixed order; None when singular."""
    det = (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
           - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
           + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]))
    if not abs(det) > 1e-18:
        return None
    x0 = (b[0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
          - A[0][1] * (b[1] * A[2][2] - A[1][2] * b[2])
          + A[0][2] * (b[1] * A[2][1] - A[1][1] * b[2])) / det
    x1 = (A[0][0] * (b[1] * A[2][2] - A[1][2] * b[2])
          - b[0] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
          + A[0][2] * (A[1][0] * b[2] - b[1] * A[2][0])) / det
    x2 = (A[0][0] * (A[1][1] * b[2] - b[1] * A[2][1])
          - A[0][1] * (A[1][0] * b[2] - b[1] * A[2][0])
          + b[0] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])) / det
    return (x0, x1, x2)


def basis(up):
    """(e1, e2): two unit vectors perpendicular to the unit `up`, e1 = up x z (the camera's optical axis) unless the
    camera looks straight up or down, then up x x."""
    u = up
    ref = (0.0, 0.0, 1.0)
    e1 = _cross(u, ref)
    n = _norm3(e1)
    if n < 1e-6:
        ref = (1.0, 0.0, 0.0)
        e1 = _cross(u, ref)
        n = _norm3(e1)
    e1 = (e1[0] / n, e1[1] / n, e1[2] / n)
    e2 = _cross(u, e1)
    return e1, e2


def rotation(psi, up, e1, e2):
    """R(psi) = [X, up, X x up] as three rows of columns: returns (X, Y, Z) axis vectors in the camera frame."""
    c, s = math.cos(psi), math.sin(psi)
    X = (c * e1[0] + s * e2[0], c * e1[1] + s * e2[1], c * e1[2] + s * e2[2])
    Z = _cross(X, up)
    return X, up, Z


def _objective(psi, up, e1, e2, P, rays):
    """(f, t): the summed squared sine of the angle between each rotated model corner and its ray, and the
    translation that makes it smallest; (inf, None) when a corner would be behind the camera."""
    X, Y, Z = rotation(psi, up, e1, e2)
    n = len(P)
    # normal equations of  sum |r_hat x (R P + t)|^2 :  A = sum (I - r r^T),  b = - sum (I - r r^T) R P
    A = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    b = [0.0, 0.0, 0.0]
    RP = []
    for k in range(n):
        px, py = P[k][0], P[k][1]
        q = (px * X[0] + py * Y[0], px * X[1] + py * Y[1], px * X[2] + py * Y[2])
        RP.append(q)
        r = rays[k]
        for i in range(3):
            for j in range(3):
                m = (1.0 if i == j else 0.0) - r[i] * r[j]
                A[i][j] += m
                b[i] -= m * q[j]
    t = _solve3(A, b)
    if t is None:
        return math.inf, None
    f = 0.0
    for k in range(n):
        r = rays[k]
        w = (RP[k][0] + t[0], RP[k][1] + t[1], RP[k][2] + t[2])
        d = w[0] * r[0] + w[1] * r[1] + w[2] * r[2]
        if not d > 0.0:
            return math.inf, None
        ww = w[0] * w[0] + w[1] * w[1] + w[2] * w[2]
        f += (ww - d * d) / ww
    return f, t


def collinear(P):
    """True when the model points lie on one line (the smallest eigenvalue of their 2 x 2 scatter is ~0)."""
    n = len(P)
    mx = sum(p[0] for p in P) / n
    my = sum(p[1] for p in P) / n
    sxx = sum((p[0] - mx) ** 2 for p in P)
    syy = sum((p[1] - my) ** 2 for p in P)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in P)
    tr, det = sxx + syy, sxx * syy - sxy * sxy
    disc = max(0.0, tr * tr / 4.0 - det)
    lam_min = tr / 2.0 - math.sqrt(disc)
    return not (lam_min > COLLINEAR_TOL * COLLINEAR_TOL * max(tr, 1e-12))


def solve(P, rays, up):
    """(psi, t, f, ambiguous) for model corners P ((X, Y) in metres, the gate frame), unit-free viewing rays (x, y, 1)
    normalised in here, and the unit `up` in the camera frame; None when nothing in front of the camera fits."""
    n = len(P)
    if n < 3 or collinear(P):
        return None
    rr = []
    for r in rays:
        m = _norm3(r)
        rr.append((r[0] / m, r[1] / m, r[2] / m))
    e1, e2 = basis(up)
    step = 2.0 * math.pi / N_SCAN
    fs = []
    for i in range(N_SCAN):
        f, _t = _objective(i * step, up, e1, e2, P, rr)
        fs.append(f)
    # local minima of the scan (circular)
    mins = []
    for i in range(N_SCAN):
        a, b, c = fs[i - 1], fs[i], fs[(i + 1) % N_SCAN]
        if math.isfinite(b) and b <= a and b <= c:
            mins.append((b, i))
    if not mins:
        return None
    mins.sort()
    best_i = mins[0][1]

    def refine(i):
        lo, hi = (i - 1) * step, (i + 1) * step
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
        f1, _ = _objective(x1, up, e1, e2, P, rr)
        f2, _ = _objective(x2, up, e1, e2, P, rr)
        for _ in range(GOLDEN_ITERS):
            if f1 <= f2:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - gr * (hi - lo)
                f1, _ = _objective(x1, up, e1, e2, P, rr)
            else:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + gr * (hi - lo)
                f2, _ = _objective(x2, up, e1, e2, P, rr)
        psi = 0.5 * (lo + hi)
        f, t = _objective(psi, up, e1, e2, P, rr)
        return psi, t, f

    psi, t, f = refine(best_i)
    if t is None or not math.isfinite(f):
        return None
    ambiguous = False
    for fm, im in mins[1:]:
        d = abs(((im - best_i + N_SCAN / 2.0) % N_SCAN) - N_SCAN / 2.0) * step
        if d >= AMBIG_SEP_RAD:
            f2 = refine(im)[2]
            if math.isfinite(f2) and f2 <= AMBIG_RATIO * max(f, 1e-12):
                ambiguous = True
                break
    return psi, t, f, ambiguous, e1, e2


def gravity_solution(uv8, mask8, inner_m, outer_m, K, dist, down_cv, make_solution):
    """The pose of the gate from the corners `mask8` selects of uv8 (distorted pixels) and the camera-frame world
    down vector `down_cv` ((right, down, forward), unit). Returns a SubsetSolution built by `make_solution(obj, uv,
    rvec, tvec, K, dist, mask8)` (gate_corners_v2._make_solution), or None.

    The pose is what the solver found (its reprojection in the real pixels is `reproj_max_px`); the caller applies
    its own bars (reprojection, facing, range)."""
    import cv2
    idx = [k for k in range(8) if bool(mask8[k]) and bool(np.isfinite(uv8[k]).all())]
    if len(idx) < 3:
        return None
    hi, ho = 0.5 * float(inner_m), 0.5 * float(outer_m)
    sq = ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))          # TL TR BR BL, +Y up (gate_corners_v2._obj_square)
    P = [(sq[k % 4][0] * (hi if k < 4 else ho), sq[k % 4][1] * (hi if k < 4 else ho)) for k in idx]
    uv = np.asarray([uv8[k] for k in idx], dtype=np.float64).reshape(-1, 1, 2)
    d = None if dist is None else np.asarray(dist, np.float64).reshape(1, -1)
    if d is not None and not np.any(d):
        d = None
    nrm = cv2.undistortPoints(uv, np.asarray(K, np.float64).reshape(3, 3), d).reshape(-1, 2)
    rays = [(float(x), float(y), 1.0) for x, y in nrm]
    up = (-float(down_cv[0]), -float(down_cv[1]), -float(down_cv[2]))
    m = _norm3(up)
    up = (up[0] / m, up[1] / m, up[2] / m)
    out = solve(P, rays, up)
    if out is None:
        return None
    psi, t, f, ambiguous, e1, e2 = out
    if ambiguous:
        return None
    X, Y, Z = rotation(psi, up, e1, e2)
    R = np.array([[X[0], Y[0], Z[0]], [X[1], Y[1], Z[1]], [X[2], Y[2], Z[2]]], dtype=np.float64)
    rvec, _ = cv2.Rodrigues(R)
    obj = np.array([[p[0], p[1], 0.0] for p in P], dtype=np.float64)
    mask = np.zeros(8, bool)
    mask[idx] = True
    sol = make_solution(obj, np.asarray([uv8[k] for k in idx], dtype=np.float64), rvec,
                        np.asarray(t, dtype=np.float64), K, d, mask)
    return sol


def drop_one_solution(uv8, mask8, inner_m, outer_m, K, dist, down_cv, make_solution, bar_px, factor):
    """DET_V3_GRAVITY_DROP_ONE: the gravity pose of the ONE one-corner-fewer subset of `mask8`'s corners that fits.

    Returns (sol, k, off_px, n_pass): `sol` a SubsetSolution (or None: refused), `k` the corner it leaves out, `off_px`
    where that corner lies from the pose's projection of it, `n_pass` how many subsets fitted `bar_px` and faced the
    camera. Accepted only with n_pass == 1 (zero: no three corners agree; two or more: no corner is the odd one out)
    and off_px > factor * bar_px (the left-out corner is an outlier under the pose, not a marginal one).
    Four corners or more in the mask; a subset's own refusals (ambiguity, collinear corners) count as not passing."""
    import cv2
    idx = [k for k in range(8) if bool(mask8[k]) and bool(np.isfinite(uv8[k]).all())]
    if len(idx) < 4:
        return None, -1, float("nan"), 0
    passed = []
    for k in idx:
        m = [bool(mask8[j]) and j != k for j in range(8)]
        gp = gravity_solution(uv8, m, inner_m, outer_m, K, dist, down_cv, make_solution)
        if gp is not None and gp.reproj_max_px <= bar_px and gp.facing > 0:
            passed.append((k, gp))
    if len(passed) != 1:
        return None, -1, float("nan"), len(passed)
    k, gp = passed[0]
    h = 0.5 * float(inner_m if k < 4 else outer_m)
    sq = ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))
    obj = np.array([[sq[k % 4][0] * h, sq[k % 4][1] * h, 0.0]], dtype=np.float64)
    d = None if dist is None else np.asarray(dist, np.float64).reshape(1, -1)
    if d is not None and not np.any(d):
        d = None
    pr, _ = cv2.projectPoints(obj, np.asarray(gp.rvec, np.float64).reshape(3, 1),
                              np.asarray(gp.tvec, np.float64).reshape(3, 1), np.asarray(K, np.float64).reshape(3, 3), d)
    off = float(np.linalg.norm(pr.reshape(2) - np.asarray(uv8[k], np.float64)))
    if not off > factor * bar_px:
        return None, k, off, 1
    return gp, k, off, 1
