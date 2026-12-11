"""A statistical stand-in for the gate detector and the map fusion's acceptance: how likely an accepted
fix is on a gate, given where the camera is, and how good it would be.

    m = detector_model.load("V1pV2")                    # or "V3", "learned I8"; detector_model_0185.json
    p = m.p_fix(range_m, view_deg, ring_frac, clear, gate, shear_deg)        # per camera frame, arrays
    s_along, s_across = m.sigma(range_m, shear_deg, gate)                    # one fix's 1-sigma, m
    F = m.fisher(p, ray_world, range_m, shear_deg, gate)                     # (..., 3, 3) expected, per frame
    fixes = m.sample(rng, cov, R_cam, shear_deg)                             # the closed-loop sim's stand-in

numpy only, no I/O beyond the JSON; the covariates are tools/localization_yaw/gate_geometry.py's (range to
the opening's centre, the angle off the gate's through-axis, the share of the ring in the picture, the
share no nearer frame hides). Fitted by tools/localization_yaw/fit_detector_model.py on run 0185 and its
re-imagings; every number below is that file's, and its `sources` say from what.

WHAT IT MODELS
  p_fix     an ACCEPTED RANGED FIX on a gate in one camera frame (the fusion's `matched`, bearing 0):
            logistic in one-hot bins of range, view angle, ring share, clear share, with 9t / 9b flags (the
            stacked pair, refused as `ambiguous` far more often than any other gate), plus a logit shift per
            bin of the rolling shutter's shear (|omega| x the measured 9.8 ms readout, degrees), fitted on
            the 10-20x racing re-imagings, and optionally dim light (inA)
  sigma     one fix's error along and across the line of sight, sqrt(a^2 + (b r)^2), from same-frame pairs of
            fixes on two gates (the map's and the detector's error, no truth needed). What pairs CANNOT see
            is what both fixes share -- the attitude, the camera's pitch -- so an attitude term r x
            att_sigma is added across the line of sight (att_sigma_deg, 0.5 deg by default: an
            ASSUMPTION, between the pad pitch's 0.05-0.09 deg IQR and 0077's 0.7 deg tilt rms). The
            shear widens it (x scale_racing_shear_*), and 9t / 9b fixes are wider (the innovation ratio)
  bearing   an accepted bearing-only sighting: per range bin with the opening's centre in the picture, its
            angular error. Inside 8 m a bearing carries nothing here: within 2 m 87 % are over 10 deg off
            (--gate-map-near-field-m refused them until 2026-10-25), and v2's two-corner bearings are wrong to ~8 m

WHAT IT DOES NOT: the venue's own backgrounds (0185's per-gate residuals are in the JSON), occlusion by
anything but another gate's frame, a lost estimator's refusals beyond what 0185 had, motion blur at a long
exposure (the flown exposure is 0-0.2 ms), the shear's direction (rows skew under yaw, stretch under pitch).
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "detector_model_0185.json")
BEARING_MIN_RANGE_M = 8.0          # v2's two-corner bearings are wrong out to here; the fusion refuses < 2 m
LIGHTS = ("as_recorded", "dim")


def _bin(x, edges):
    """Index of each x in the bins (edges: a list, None = open top)."""
    e = np.array([np.inf if v is None else v for v in edges], float)
    return np.clip(np.digitize(np.asarray(x, float), e[1:-1]), 0, len(e) - 2)


class DetectorModel:
    def __init__(self, doc, detector="V1pV2", light="as_recorded", att_sigma_deg=0.5, rate=True):
        if detector not in doc["detectors"]:
            raise ValueError(f"detector {detector!r}: one of {sorted(doc['detectors'])}")
        if light not in LIGHTS:
            raise ValueError(f"light {light!r}: one of {LIGHTS}")
        self.doc, self.name, self.light = doc, detector, light
        d = doc["detectors"][detector]
        b, nm = doc["bins"], doc["bin_names"]
        pf = d["p_fix"]
        self.edges = dict(range=b["range_m"], view=b["view_deg"], ring=b["ring_frac"], clear=b["clear"],
                          shear=b["shear_deg"], bearing=b["bearing_range_m"])
        self.c0 = pf["intercept"]
        self.c_range = np.array([pf["range"][k] for k in nm["range"]])
        self.c_view = np.array([pf["view"][k] for k in nm["view"]])
        self.c_ring = np.array([pf["ring_frac"][k] for k in nm["ring_frac"]])
        self.c_clear = np.array([pf["clear"][k] for k in nm["clear"]])
        self.c_9t, self.c_9b = pf["gate_9t"], pf["gate_9b"]
        self.c_shear = (np.array([d["rate"]["shear"][k] for k in nm["shear"]]) if rate and "rate" in d
                        else np.zeros(len(nm["shear"])))
        if light == "dim":
            self.c0 += d["dim"]["intercept"]
            self.c_9t += d["dim"]["gate_9t"]
            self.c_9b += d["dim"]["gate_9b"]
        e = d["error"]
        self.a_along, self.b_along = e["a_along"], e["b_along"]
        self.a_across, self.b_across = e["a_across"], e["b_across"]
        self.k_shear_lo = e.get("scale_racing_shear_under_2deg") or 1.0
        self.k_shear_hi = e.get("scale_racing_shear_over_2deg") or 1.0
        self.k_gate9 = e["innovation_median_gate9_m"] / e["innovation_median_other_m"]
        self.att_sigma = math.radians(float(att_sigma_deg))
        br = d["bearing"]
        self.p_bearing_bins = np.array([r["p_bearing"] for r in br])
        self.bearing_sig_bins = np.radians([r["err_rs_deg"] if r["err_rs_deg"] is not None else 90.0 for r in br])

    # ---------------------------------------------------------------------------- the fix itself --
    def logit(self, range_m, view_deg, ring_frac, clear, gate, shear_deg=0.0):
        g = np.asarray(gate)
        z = (self.c0 + self.c_range[_bin(range_m, self.edges["range"])]
             + self.c_view[_bin(view_deg, self.edges["view"])]
             + self.c_ring[_bin(ring_frac, self.edges["ring"])]
             + self.c_clear[_bin(clear, self.edges["clear"])]
             + self.c_9t * (g == "9t") + self.c_9b * (g == "9b")
             + self.c_shear[_bin(np.broadcast_to(shear_deg, np.shape(range_m)), self.edges["shear"])])
        return z

    def p_fix(self, range_m, view_deg, ring_frac, clear, gate, shear_deg=0.0):
        """P(an accepted ranged fix on this gate in one camera frame). 0 where no ring is in the picture."""
        p = 1.0 / (1.0 + np.exp(-self.logit(range_m, view_deg, ring_frac, clear, gate, shear_deg)))
        return np.where(np.asarray(ring_frac) > 0.0, p, 0.0)

    def sigma(self, range_m, shear_deg=0.0, gate=None):
        """(sigma along the line of sight, sigma across it), m: one accepted fix's implied position."""
        r = np.asarray(range_m, float)
        sh = np.asarray(shear_deg, float)
        # 0185 as recorded is under 0.6 deg of shear at its 99th percentile: the fit's own scale there
        k = np.select([sh <= 0.5, sh <= 2.0], [1.0, self.k_shear_lo], self.k_shear_hi)
        if gate is not None:
            k = k * np.where(np.isin(np.asarray(gate), ("9t", "9b")), self.k_gate9, 1.0)
        s_al = k * np.sqrt(self.a_along ** 2 + (self.b_along * r) ** 2)
        s_ac = np.sqrt((k * np.sqrt(self.a_across ** 2 + (self.b_across * r) ** 2)) ** 2 + (r * self.att_sigma) ** 2)
        return s_al, s_ac

    def fisher(self, p, ray, range_m, shear_deg=0.0, gate=None):
        """The expected information on the drone's position from one frame's fixes, (..., 3, 3), summed
        over the last axis of p (the gates). ray (..., G, 3): unit lines of sight in the world."""
        s_al, s_ac = self.sigma(range_m, shear_deg, gate)
        u = np.asarray(ray, float)
        uu = u[..., :, None] * u[..., None, :]
        eye = np.eye(3)
        F = (1.0 / s_ac ** 2)[..., None, None] * (eye - uu) + (1.0 / s_al ** 2)[..., None, None] * uu
        return np.sum(np.asarray(p)[..., None, None] * F, axis=-3)

    # ------------------------------------------------------------------------- bearing-only sightings --
    def p_bearing(self, range_m, centre_in):
        r = np.asarray(range_m, float)
        p = self.p_bearing_bins[_bin(r, self.edges["bearing"])]
        return np.where(np.asarray(centre_in) & (r >= BEARING_MIN_RANGE_M), p, 0.0)

    def bearing_fisher(self, p, ray, range_m):
        """A bearing's information: across the line of sight only, sigma = r x its angular error."""
        r = np.asarray(range_m, float)
        s = np.maximum(r * self.bearing_sig_bins[_bin(r, self.edges["bearing"])], 1e-3)
        u = np.asarray(ray, float)
        F = (1.0 / s ** 2)[..., None, None] * (np.eye(3) - u[..., :, None] * u[..., None, :])
        return np.sum(np.asarray(p)[..., None, None] * F, axis=-3)

    # ----------------------------------------------------------------------- the simulator's stand-in --
    def sample(self, rng, cov, gates, shear_deg=0.0, nu=4.0, bearings=True):
        """One camera frame's sightings drawn from the model, for a closed-loop simulator in place of the
        detector and the map fusion's acceptance. cov: gate_geometry.Geometry.covariates for ONE pose
        (arrays (1, G) or (G,)), gates: map_fusion.load_map(). Returns a list of dicts: label, ranged
        (bool), d_world (the drawn lens-to-gate vector, NED; for a bearing the unit ray), the truth's
        range. Errors are Student-t (nu 4, the fit's own likelihood) along and across the line of sight."""
        g = np.array([x["label"] for x in gates])
        r = np.ravel(cov["range_m"])
        p = np.ravel(self.p_fix(r, np.ravel(cov["view_deg"]), np.ravel(cov["ring_frac"]), np.ravel(cov["clear"]),
                                g, shear_deg))
        d = np.reshape(cov["d_world"], (-1, 3))
        u = d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        s_al, s_ac = self.sigma(r, shear_deg, g)
        out = []
        for j in np.nonzero(rng.random(len(p)) < p)[0]:
            w = math.sqrt(nu / rng.chisquare(nu))
            a, b = np.cross(u[j], [0.0, 0.0, 1.0]), None
            a = a / max(np.linalg.norm(a), 1e-9) if np.linalg.norm(a) > 1e-6 else np.array([1.0, 0.0, 0.0])
            b = np.cross(u[j], a)
            e = w * (s_al[j] * rng.standard_normal() * u[j] + s_ac[j] * (rng.standard_normal() * a + rng.standard_normal() * b))
            out.append(dict(label=str(g[j]), ranged=True, d_world=d[j] + e, range_m=float(r[j])))
        if bearings:
            pb = np.ravel(self.p_bearing(r, np.ravel(cov["centre_in"])))
            taken = {o["label"] for o in out}
            sb = self.bearing_sig_bins[_bin(r, self.edges["bearing"])]
            for j in np.nonzero(rng.random(len(pb)) < pb)[0]:
                if str(g[j]) in taken:
                    continue
                a = np.cross(u[j], [0.0, 0.0, 1.0])
                a /= max(np.linalg.norm(a), 1e-9)
                b = np.cross(u[j], a)
                v = u[j] + sb[j] * (rng.standard_normal() * a + rng.standard_normal() * b)
                out.append(dict(label=str(g[j]), ranged=False, d_world=v / np.linalg.norm(v), range_m=float(r[j])))
        return out


def load(detector="V1pV2", path=MODEL_PATH, **kw):
    with open(path, encoding="utf-8") as fh:
        return DetectorModel(json.load(fh), detector, **kw)


def detectors(path=MODEL_PATH):
    with open(path, encoding="utf-8") as fh:
        return sorted(json.load(fh)["detectors"])
