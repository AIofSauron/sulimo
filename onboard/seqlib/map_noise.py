"""The map fusion from the command line: its noise model (map_fusion.Noise, with the measured-covariance option
--gate-map-pose-cov, the measured map term and floors, the row covariance), its map (--gate-map-file) and its other keyword
arguments (GPN's switches: the partial rows, the point convention, the near-field rule, capture epochs, the map states). One
place for the three callers that build a fusion (the flight's start_map, the native-fusion twin, the ROS bundle), so they
cannot disagree about it. Every switch off leaves the constructor call as it was."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def pose_cov_noise_path(a):
    """--gate-map-cov-noise as an absolute path (repository-relative names resolve against the repository)."""
    p = a.gate_map_cov_noise
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def worker_rows(a, params):
    """The parameter rows --gate-map-pose-cov adds for the detector's process (the Python worker, the ROS bundle): the noise file, and
    the partial range sigma switched on without its demotion (DET_V3_PARTIAL_RANGE_CONDITIONING with the bar out of reach: the sigma is
    computed, no partial is demoted, the sightings are the flown ones). [] with the option off."""
    if not a.gate_map_pose_cov:
        return []
    rows = [["POSE_COV_NOISE_FILE", pose_cov_noise_path(a), "derived: --gate-map-pose-cov"]]
    if not params.get("DET_V3_PARTIAL_RANGE_CONDITIONING"):
        rows.append(["DET_V3_PARTIAL_RANGE_CONDITIONING", True, "derived: --gate-map-pose-cov (the sigma, not the demotion)"])
        rows.append(["DET_V3_PARTIAL_RANGE_SIGMA_MAX", 1.0e9, "derived: --gate-map-pose-cov (no demotion)"])
    return rows


def map_noise(a):
    """map_fusion.Noise for these arguments: the fixed model (every default) unless --gate-map-pose-cov, with the measured map
    term (--gate-map-main-sigma-hv), floors (--gate-map-floors, --gate-map-bearing-floor, --gate-map-v3-floors) and row
    covariance (--gate-map-row-cov) when asked for."""
    import map_fusion
    hv = getattr(a, "gate_map_main_sigma_hv_v", None)       # --gate-map-main-sigma-hv (args._check_args parses it)
    extra = {} if hv is None else dict(map_hv=hv)             # off: not passed, the constructor as before
    if getattr(a, "gate_map_floors", "off") == "measured":    # gsc-fbgate: the fixed model's floors measured on the current detector
        extra.update(r_floor=map_fusion.FLOORS_MEASURED[0], t_floor=map_fusion.FLOORS_MEASURED[1])
        if getattr(a, "gate_map_bearing_floor", "fixed") == "fixed":   # det-closemodes3: bearing rows keep the fixed model's floor
            extra.update(bearing_t_floor=map_fusion.Noise().t_floor)
    elif getattr(a, "gate_map_floors", "off") == "method":    # ... per detector method (others keep the defaults)
        extra.update(floors_by_method=map_fusion.FLOORS_BY_METHOD)
    if getattr(a, "gate_map_v3_floors", "off") == "measured":  # gsc-cascade: the cascade's V3 rows ("v3/...") get V3's own floors
        extra.update(floors_by_prefix=map_fusion.FLOORS_V3)
    if getattr(a, "gate_map_row_cov", False):                 # det-closemodes: a row's own covariance bounds the fixed model's sigmas
        extra.update(row_cov=True)
    if not a.gate_map_pose_cov:
        return map_fusion.Noise(**extra)
    return map_fusion.Noise(pose_cov=True, cov_scale=a.gate_map_cov_scale, cov_floor_m=a.gate_map_cov_floor_m,
                            cov_map_sigma=a.gate_map_cov_map_sigma, cov_normal_floor_deg=a.gate_map_cov_normal_floor_deg, **extra)


def map_gates(a):
    """The fusion's map (--gate-map-file; 'survey', what flew, by default)."""
    import map_fusion
    return map_fusion.load_map(getattr(a, "gate_map_file", "survey"))


def map_kwargs(a):
    """map_fusion.MapFusion's (and NativeMapFusion's) keyword arguments these options add to start_map's fixed ones: each only
    when it is on, so with every switch off the call is the one that flew."""
    kw = {}
    if getattr(a, "gate_map_view_corr", False):
        kw["view_corr"] = True
        if getattr(a, "gate_map_view_rho", None):
            kw["view_rho"] = tuple(float(x) for x in str(a.gate_map_view_rho).split(","))
        if getattr(a, "gate_map_view_rho_cross", None) is not None:
            kw["view_rho_cross"] = float(a.gate_map_view_rho_cross)
        if getattr(a, "gate_map_view_rho_pp", None) is not None:
            kw["view_rho_pp"] = float(a.gate_map_view_rho_pp)
        if getattr(a, "gate_map_view_rho_partial", None) is not None:
            kw["view_rho_partial"] = float(a.gate_map_view_rho_partial)
    if getattr(a, "gate_map_near_field_m", 0.0):
        kw["near_field_m"] = float(a.gate_map_near_field_m)
    if getattr(a, "gate_map_point", "as_is") not in (None, "as_is"):
        kw["point"] = a.gate_map_point
    if getattr(a, "gate_map_states", False):
        kw["map_states"] = True
    if getattr(a, "gate_map_capture_epochs", False):
        kw["capture_epochs"] = True
    if getattr(a, "gate_map_oosm_s", 0.0):
        kw["oosm_s"] = float(a.gate_map_oosm_s)
    kw.update(getattr(a, "gate_map_partial_kw", None) or {})
    if getattr(a, "gate_map_lost_exit_frames", 0):     # the lost exit (map_fusion._lost_exit; on by default since 2026-11-22)
        kw["lost_exit_frames"] = int(a.gate_map_lost_exit_frames)
        kw["lost_exit_margin"] = float(a.gate_map_lost_exit_margin)
    return kw
