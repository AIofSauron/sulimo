"""The close-range pose head's sigma temperature (DET_NET_AUX_HEAD_T, DET_NET_AUX_HEAD_T_BANDS): one value, or one per band of the
head's PREDICTED range |t|. Pure Python, no dependencies.

The head's three position sigmas, its covariance and its normal sigma are multiplied by T where the head RUNS:
tools/sim_racing/amodal_server.py (closed-loop sim, --head-temperature / --head-temperature-bands) and tools/eval/gen_pose_head.py (the
replays' aux npz). gate_net.aux_head_pick then judges the scaled sigmas (DET_NET_AUX_HEAD_SIG_MAX / _SIG_REL / _SIG_BIG). The board does not
run the pose head yet (flight_client/aux_heads.py has only the corner head), so on the board the keys are read and checked only.

A bands spec is "HI:T,HI:T,...": HI strictly increasing (m), each T > 0. A detection whose |t| < HI takes the first such band's T; past the
last HI it takes the last band's T. An empty spec (None, "") means the single T for every range, the arithmetic exactly as before the bands
(pv5: T 1.09). pv6 (2026-10-24): 1.2:1.19,3.0:1.13,4.8:1.20,6.0:1.34, fitted on sim L3s1e11 + real validation (ML_POSE_ESTIMATION.md).
"""
import math


class TemperatureBandsError(ValueError):
    pass


def parse_bands(spec):
    """'HI:T,...' -> ((hi, t), ...); None / '' / () -> (). Raises TemperatureBandsError on a malformed spec."""
    if spec is None:
        return ()
    if isinstance(spec, (list, tuple)):
        bands = tuple((float(hi), float(t)) for hi, t in spec)
    else:
        s = str(spec).strip()
        if not s:
            return ()
        bands = []
        for part in s.split(","):
            hi_t = part.strip().split(":")
            if len(hi_t) != 2:
                raise TemperatureBandsError("head temperature bands %r: %r is not HI:T" % (spec, part))
            try:
                bands.append((float(hi_t[0]), float(hi_t[1])))
            except ValueError:
                raise TemperatureBandsError("head temperature bands %r: %r is not two numbers" % (spec, part)) from None
        bands = tuple(bands)
    prev = 0.0
    for hi, t in bands:
        if not (math.isfinite(hi) and math.isfinite(t)) or t <= 0.0 or hi <= prev:
            raise TemperatureBandsError("head temperature bands %r: HI must increase from > 0 and every T be > 0 and finite" % (spec,))
        prev = hi
    return bands


def check_single(t):
    t = float(t)
    if not (math.isfinite(t) and t > 0.0):
        raise TemperatureBandsError("head temperature %r must be > 0 and finite" % (t,))
    return t


def temperature(range_m, t_single, bands=()):
    """The T for a head detection whose predicted range is range_m: the band's, or t_single when there are no bands (returned as given,
    so the single-T path's arithmetic is unchanged)."""
    if not bands:
        return t_single
    for hi, t in bands:
        if range_m < hi:
            return t
    return bands[-1][1]


def format_bands(bands):
    return ",".join("%g:%g" % (hi, t) for hi, t in bands)
