"""Gate pose from corners: planar PnP on the eight corners of one gate, with the corners' own pixel uncertainty carried to the pose.

Both squares share the gate's plane (the 'toward' face; the 0.10 m depth is handled by a second pass that moves the model plane to the
camera's side).  A pose is (R, t) of the gate frame in the camera frame: t is the opening's centre, R[:, 2] the plane normal.  The two
squares are D4-symmetric, so the in-plane rotation is ambiguous by quarter turns; the CENTRE and the NORMAL are not, and those are what
is scored.

The covariance is the Gauss-Newton one, (J^T W J)^-1 over the corners' normalised-image residuals with W = 1 / sigma^2 (sigma from the
network's per-corner uncertainty, converted from pixels to normalised units by the focal length): the pose uncertainty a filter would
be handed.
"""
import cv2
import numpy as np

import camera as cam_mod

OUTER = 2.69875
INNER = 1.4986
DEPTH_HALF = 0.05
# the model corners in slot order (in_tl in_tr in_br in_bl out_tl out_tr out_br out_bl), x right, y down, gate plane z = 0
_HI, _HO = INNER / 2.0, OUTER / 2.0
MODEL = np.array([[-_HI, -_HI, 0], [_HI, -_HI, 0], [_HI, _HI, 0], [-_HI, _HI, 0],
                  [-_HO, -_HO, 0], [_HO, -_HO, 0], [_HO, _HO, 0], [-_HO, _HO, 0]], float)


def _resid(rvec, tvec, pts3, pts2):
    proj, _ = cv2.projectPoints(pts3, rvec, tvec, np.eye(3), None)
    return (proj.reshape(-1, 2) - pts2)


def solve(cam, uv, use, sigma_px=None, f_eff=None):
    """uv (8, 2) picture pixels, use (8,) bool, sigma_px (8,) or None.  Returns dict(R, t, cov_t (3, 3), cov_n_deg, rms_norm, n)
    or None when fewer than four corners are usable or the solve fails."""
    use = np.asarray(use, bool) & np.isfinite(uv).all(1)
    if use.sum() < 4:
        return None
    xy = cam.unproject(uv[use])                           # normalised image coordinates (x / z, y / z)
    pts3 = MODEL[use].copy()
    f = float(f_eff if f_eff is not None else cam.K[0, 0] * cam_mod.SCALE)
    best = None
    for side in (0, 1):
        if side == 1 and best is None:
            break
        if side == 1:
            # second pass: the model plane on the camera's side of the opening (gt_corners' 'toward' face)
            toward = -DEPTH_HALF if (best["R"][:, 2] @ best["t"]) > 0 else DEPTH_HALF
            pts3 = MODEL[use].copy()
            pts3[:, 2] = toward
        try:
            n_sol, rvecs, tvecs, errs = cv2.solvePnPGeneric(pts3, xy.reshape(-1, 1, 2), np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            return None
        if n_sol == 0:
            return None
        k = int(np.argmin([float(np.mean(_resid(r, t, pts3, xy) ** 2)) for r, t in zip(rvecs, tvecs)]))
        rvec, tvec = rvecs[k].copy(), tvecs[k].copy()
        w = np.ones(len(pts3)) if sigma_px is None else 1.0 / np.maximum(np.asarray(sigma_px, float)[use] / f, 1e-4)
        rvec, tvec = _refine(rvec, tvec, pts3, xy, w)
        R = cv2.Rodrigues(rvec)[0]
        best = dict(R=R, t=tvec.reshape(3), rvec=rvec, pts3=pts3, xy=xy, w=w)
    if not np.isfinite(best["t"]).all() or best["t"][2] <= 0:
        return None
    J = _jac(best["rvec"], best["t"], best["pts3"]) * np.repeat(best["w"], 2)[:, None]
    JtJ = J.T @ J
    try:
        cov = np.linalg.inv(JtJ + 1e-12 * np.eye(6))
    except np.linalg.LinAlgError:
        cov = np.full((6, 6), np.inf)
    r = _resid(best["rvec"], best["t"], best["pts3"], best["xy"]) * best["w"][:, None]
    # normal uncertainty: the rotation block's covariance mapped to the normal's direction
    cov_rot = cov[:3, :3]
    cov_n = _normal_cov(best["rvec"], cov_rot, best["R"])
    return dict(R=best["R"], t=best["t"], cov_t=cov[3:, 3:], cov_n_deg=float(np.degrees(np.sqrt(max(np.trace(cov_n) / 2.0, 0.0)))),
                rms_norm=float(np.sqrt(np.mean(r ** 2))), n=int(use.sum()))


def _normal_cov(rvec, cov_rot, R):
    """Covariance of the plane normal R[:, 2] from the rvec covariance, by finite differences of Rodrigues."""
    J = np.zeros((3, 3))
    base = R[:, 2]
    for i in range(3):
        d = np.zeros(3)
        d[i] = 1e-6
        J[:, i] = (cv2.Rodrigues(rvec.reshape(3) + d)[0][:, 2] - base) / 1e-6
    return J @ cov_rot @ J.T


def _jac(rvec, tvec, pts3):
    _, jac = cv2.projectPoints(pts3, rvec, tvec.reshape(3, 1), np.eye(3), None)
    return jac[:, :6]


def _refine(rvec, tvec, pts3, xy, w, iters=15):
    rvec, tvec = rvec.reshape(3, 1).astype(float), tvec.reshape(3, 1).astype(float)
    lam = 1e-3
    wr = np.repeat(w, 2)

    def cost(rv, tv):
        r = _resid(rv, tv, pts3, xy).reshape(-1) * wr
        return float(r @ r)

    c = cost(rvec, tvec)
    for _ in range(iters):
        J = _jac(rvec, tvec, pts3) * wr[:, None]
        r = _resid(rvec, tvec, pts3, xy).reshape(-1) * wr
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


def gate_truth_in_camera(p_gate, axis, c0, Rcv):
    """(t (3,), normal (3,)) of a gate in the camera frame: the opening's centre and the plane normal."""
    return Rcv.T @ (np.asarray(p_gate, float) - c0), Rcv.T @ np.asarray(axis, float)


def normal_error_deg(n_est, n_true):
    c = abs(float(np.dot(n_est, n_true)) / (np.linalg.norm(n_est) * np.linalg.norm(n_true)))
    return float(np.degrees(np.arccos(min(1.0, c))))
