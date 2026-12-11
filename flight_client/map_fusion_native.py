"""map_fusion.MapFusion in C++ (native/eskf/map_fusion.cpp, in the _eskf15_native module): stage
2b of the C++ port (docs/architecture/cpp-port-and-ros2.md). start_sequence --native-est on flies
it in place of map_fusion.MapFusion.

The same constructor, the same attributes the sequence reads (gates, labels, P_L, axes,
cam_offset, noise, reloc.hyps, reloc.heading, the counters, t_last_accepted, relocs, hist) and
the same calls (reset, lost_s, init_from_gate, start_lost, reset_pose, offer), with the same
results: offer's FrameResult carries map_fusion.py's record dicts key for key, and the frame's
sightings get their normalised normal_body written back, as map_fusion.py assigns it (and, with
point "mid", the moved pos_body and point).

GPN's fusion switches are here too, every one default off (map_fusion.MapFusion's arguments of the
same names): the rank-k partial rows (partial, partial_floor_m, partial_map_sigma, stack_margin,
alias_consider, stack_kind_assoc, partial_tau_s, partial_corr_tau_s / _eta / _consider,
partial_corr_map, map_sigma_hv), the point convention (point), the measured map term and floors
(Noise map_hv, r_floor / t_floor, bearing_t_floor, floors_by_method, floors_by_prefix, row_cov),
the near-field rule (near_field_m), the map states (map_states) and capture_epochs. Not in C++:
the two-hypothesis stack and re-acquisition (stack_mh, mh_v2, reacquire), refused.

The filter must be the C++ one with its orchestration in C++ too (eskf15_native.make_full_class,
ESKF15_NATIVE_FULL): offer, init_from_gate and the re-anchors act on its core directly. A
Python filter or the flown class is refused (TypeError).

Held to map_fusion.py by flight_client/test_map_fusion_native.py, and with the rest of the
stack to the regression baseline by tools/replay/run.py check --native-est.
"""
import numpy as np

import map_fusion
from map_fusion import FrameResult

try:
    import _eskf15_native as _n
except ImportError as _e:                                   # pragma: no cover
    raise ImportError("--native-est on but the C++ estimator is not built for this Python: "
                      f"run native/build.sh eskf ({_e})") from _e


class _RelocView:
    """map_fusion.Reloc's face over the C++ hypothesis list: hyps (a snapshot, as dicts),
    heading (settable: start_lost opens it to pi), reset(); its settings as attributes."""

    def __init__(self, owner, py_reloc):
        self._o = owner
        self.tol_m, self.window_s, self.drift_mps = py_reloc.tol_m, py_reloc.window_s, py_reloc.drift_mps
        self.n_snap, self.prior_k, self.yaw_from_filter = py_reloc.n_snap, py_reloc.prior_k, py_reloc.yaw_from_filter

    @property
    def hyps(self):
        return self._o._c.reloc_hyps

    @property
    def heading(self):
        return self._o._c.reloc_heading

    @heading.setter
    def heading(self, value):
        self._o._c.reloc_heading = float(value)

    def reset(self):
        self._o._c.reloc_reset()


class NativeMapFusion:
    """map_fusion.MapFusion's interface on the C++ fusion. See the module docstring."""

    STATUSES = map_fusion.MapFusion.STATUSES

    def __init__(self, gates, noise=None, reloc=None, att_couple=1.0, tau_c=1.0, assoc_conf=0.99,
                 assoc_margin=5.0, assoc_normal_deg=8.0, bearing_margin=10.0, normal_tilt_max_deg=20.0,
                 lost_sigma_m=3.5, joint=True, bearing_only=True, sigma_p0=1.0, sigma_v0=1.0, snap=True,
                 max_cands=3, max_joint=4, cam_offset=None, normal_max_range_m=0.0, near_field_m=0.0,
                 bearing_range_ratio=0.0, view_corr=False, point="as_is", map_states=False, capture_epochs=False,
                 partial=False, partial_floor_m=0.05, partial_map_sigma=0.15, stack_margin=13.8, alias_consider=False,
                 stack_kind_assoc=False, partial_tau_s=0.0, partial_corr_tau_s=0.0, partial_corr_eta=0.25,
                 partial_corr_consider=False, map_sigma_hv=None, partial_corr_map="iso", stack_mh=False, reacquire=False,
                 mh_v2=False, oosm_s=0.0, lost_exit_frames=0, lost_exit_margin=13.8, view_rho=None, view_rho_cross=None, view_rho_pp=None, view_rho_partial=None, **kw):
        import eskf15
        if stack_mh or reacquire or mh_v2:
            raise ValueError("NativeMapFusion: stack_mh / reacquire / mh_v2 (--gate-map-stack-mh / -reacquire) are the Python "
                             "fusion's only")
        if kw:
            raise TypeError("NativeMapFusion: unexpected arguments %s" % sorted(kw))
        if partial_corr_map not in map_fusion.PARTIAL_CORR_MAPS:
            raise ValueError("partial_corr_map %r: one of %s" % (partial_corr_map, map_fusion.PARTIAL_CORR_MAPS))
        if float(bearing_range_ratio) != 0.0 and not float(bearing_range_ratio) > 1.0:
            raise ValueError("bearing_range_ratio %r: 0 (off) or above 1" % (bearing_range_ratio,))
        if point not in map_fusion.POINTS:
            raise ValueError("point %r: one of %s" % (point, map_fusion.POINTS))
        if not map_fusion.RANGED_BEATS_BEARING:
            raise NotImplementedError("NativeMapFusion is the RANGED_BEATS_BEARING order only (map_fusion.py)")
        self.gates = list(gates)
        self.P_L = np.array([g["p"] for g in self.gates])
        self.axes = np.array([g["axis"] for g in self.gates])
        self.labels = [g["label"] for g in self.gates]
        if cam_offset is None:
            import camera_model
            cam_offset = camera_model.CAM_OFFSET_BODY
        self.cam_offset = np.asarray(cam_offset, float).reshape(3)
        self.noise = noise if noise is not None else map_fusion.Noise()
        py_reloc = reloc if reloc is not None else map_fusion.Reloc()
        nz = self.noise
        self._c = _n.MapFusion(
            [dict(gate_id=int(g["gate_id"]), label=str(g["label"]), p=np.asarray(g["p"], float),
                  axis=np.asarray(g["axis"], float)) for g in self.gates],
            dict(k_r=float(nz.k_r), r_floor=float(nz.r_floor), k_t=float(nz.k_t), t_floor=float(nz.t_floor),
                 map_sigma=float(nz.map_sigma), bearing_sigma_r=float(nz.bearing_sigma_r),
                 bearing_t_scale=float(nz.bearing_t_scale), normal_sigma_deg=float(nz.normal_sigma_deg),
                 fit_sigma=bool(nz.fit_sigma), px_safety=float(nz.px_safety), pose_cov=bool(nz.pose_cov),
                 cov_scale=float(nz.cov_scale), cov_floor_m=float(nz.cov_floor_m), cov_map_sigma=float(nz.cov_map_sigma),
                 cov_normal_floor_deg=float(nz.cov_normal_floor_deg),
                 map_hv=None if getattr(nz, "map_hv", None) is None else (float(nz.map_hv[0]), float(nz.map_hv[1])),
                 bearing_t_floor=getattr(nz, "bearing_t_floor", None),
                 floors_by_method=getattr(nz, "floors_by_method", None),
                 floors_by_prefix=(None if getattr(nz, "floors_by_prefix", None) is None
                                   else list(nz.floors_by_prefix.items())),       # the Noise's longest-first order
                 row_cov=bool(getattr(nz, "row_cov", False))),
            dict(tol_m=float(py_reloc.tol_m), heading=float(py_reloc.heading), window_s=float(py_reloc.window_s),
                 drift_mps=float(py_reloc.drift_mps), n_snap=int(py_reloc.n_snap), prior_k=float(py_reloc.prior_k),
                 yaw_from_filter=bool(py_reloc.yaw_from_filter)),
            dict(att_couple=float(att_couple), tau_c=float(tau_c), assoc_conf=float(assoc_conf),
                 assoc_margin=float(assoc_margin), assoc_normal_deg=float(assoc_normal_deg),
                 bearing_margin=float(bearing_margin), normal_tilt_max_deg=float(normal_tilt_max_deg),
                 lost_sigma_m=float(lost_sigma_m), joint=bool(joint), bearing_only=bool(bearing_only),
                 snap=bool(snap), sigma_p0=float(sigma_p0), sigma_v0=float(sigma_v0), max_cands=int(max_cands),
                 max_joint=int(max_joint), normal_max_range_m=float(normal_max_range_m),
                 sigma_y0=float(eskf15.SIGMA_Y0), near_field_m=float(near_field_m),
                 bearing_range_ratio=float(bearing_range_ratio), view_corr=bool(view_corr), point=str(point),
                 map_states=bool(map_states), capture_epochs=bool(capture_epochs), oosm_s=float(oosm_s), partial=bool(partial),
                 partial_floor_m=float(partial_floor_m), partial_map_sigma=float(partial_map_sigma),
                 stack_margin=float(stack_margin), alias_consider=bool(alias_consider),
                 stack_kind_assoc=bool(stack_kind_assoc), partial_tau_s=float(partial_tau_s),
                 partial_corr_tau_s=float(partial_corr_tau_s), partial_corr_eta=float(partial_corr_eta),
                 partial_corr_consider=bool(partial_corr_consider),
                 map_sigma_hv=None if map_sigma_hv is None else (float(map_sigma_hv[0]), float(map_sigma_hv[1])),
                 partial_corr_map=str(partial_corr_map), lost_exit_frames=int(lost_exit_frames),
                 lost_exit_margin=float(lost_exit_margin),
                 # view_corr's correlation model (map_fusion.hpp Settings view_rho_*); omitted: the C++ defaults (0.7, 3.5 deg, 0.5; 1)
                 **({} if view_rho is None else dict(view_rho_peak=float(view_rho[0]), view_rho_deg=float(view_rho[1]),
                                                     view_rho_lnr=float(view_rho[2]),
                                                     view_rho_floor=float(view_rho[3]) if len(view_rho) > 3 else 0.0)),
                 **({} if view_rho_cross is None else dict(view_rho_cross=float(view_rho_cross))),
                 **({} if view_rho_pp is None else dict(view_rho_pp=float(view_rho_pp))),
                 **({} if view_rho_partial is None else dict(view_rho_partial=float(view_rho_partial)))),
            self.cam_offset)
        self.partial, self.capture_epochs, self.view_corr = bool(partial), bool(capture_epochs), bool(view_corr)
        self.oosm_us = int(round(float(oosm_s) * 1e6))
        self.stack_mh = self.reacquire = False
        self.point = str(point)
        self.map_states = bool(map_states)                  # gsc-fbgate: map_fusion.MapFusion map_states, in C++
        # the partial rows' settings as map_fusion.MapFusion holds them (read-only mirrors; the C++ has its own copy)
        self.partial_floor_m, self.partial_map_sigma = float(partial_floor_m), float(partial_map_sigma)
        self.stack_margin = float(stack_margin)
        self.alias_consider, self.stack_kind_assoc = bool(alias_consider), bool(stack_kind_assoc)
        self.partial_tau_s, self.partial_corr_tau_s = float(partial_tau_s), float(partial_corr_tau_s)
        self.partial_corr_eta, self.partial_corr_consider = float(partial_corr_eta), bool(partial_corr_consider)
        self.map_sigma_hv = None if map_sigma_hv is None else (float(map_sigma_hv[0]), float(map_sigma_hv[1]))
        # map_states puts the map term in the opening's own state (MapFusion forces "bias" there too)
        self.partial_corr_map = "bias" if (self.map_states and self.partial and self.partial_corr_tau_s > 0) else str(partial_corr_map)
        self.reloc = _RelocView(self, py_reloc)
        self.att_couple, self.tau_c = float(att_couple), float(tau_c)
        self.lost_sigma_m, self.snap = float(lost_sigma_m), bool(snap)
        self.lost_exit_frames, self.lost_exit_margin = int(lost_exit_frames), float(lost_exit_margin)
        self.sigma_p0, self.sigma_v0 = float(sigma_p0), float(sigma_v0)
        self.normal_max_range_m = float(normal_max_range_m)
        self.near_field_m = float(near_field_m)
        self.bearing_range_ratio = float(bearing_range_ratio)

    # ------------------------------------------------------------ the counters --
    n_offered = property(lambda s: s._c.n_offered)
    n_accepted = property(lambda s: s._c.n_accepted)
    n_bearing = property(lambda s: s._c.n_bearing)
    n_reloc = property(lambda s: s._c.n_reloc)
    n_frames = property(lambda s: s._c.n_frames)
    n_late = property(lambda s: s._c.n_late)
    n_oosm = property(lambda s: s._c.n_oosm)
    n_redo = property(lambda s: s._c.n_redo)
    n_partial = property(lambda s: s._c.n_partial)
    n_partial_accepted = property(lambda s: s._c.n_partial_accepted)
    n_lost_exit = property(lambda s: s._c.n_lost_exit)
    lost_exits = property(lambda s: s._c.lost_exits)
    t_fused_us = property(lambda s: s._c.t_fused_us)
    t_last_accepted = property(lambda s: s._c.t_last_accepted)
    relocs = property(lambda s: s._c.relocs)
    hist = property(lambda s: s._c.hist)

    # --------------------------------------------------------------- the calls --
    def reset(self):
        self._c.reset()

    def map_point(self, s):
        """map_fusion.MapFusion.map_point (the Python conversion: the C++ one in offer / init_from_gate is held to it)."""
        if self.point == "mid":
            map_fusion.to_mid_plane(s, self.cam_offset)
        return s

    def lost_s(self, t_now):
        return self._c.lost_s(float(t_now))

    def init_from_gate(self, sightings, eskf, label, roll, pitch, max_range_m=12.0, max_reproj_px=1.0):
        return self._c.init_from_gate(list(sightings), eskf, str(label), float(roll), float(pitch),
                                      float(max_range_m), float(max_reproj_px))

    def start_lost(self, eskf):
        self._c.start_lost(eskf)

    def reset_pose(self, eskf, p_new):
        self._c.reset_pose(eskf, np.asarray(p_new, float))

    def offer(self, sightings, eskf, t_now, level_rp=None):
        """map_fusion.MapFusion.offer: one frame's sightings, under the estimator's lock."""
        sightings = list(sightings)
        records, lost, reloc, cap_us, redo = self._c.offer(sightings, eskf, None if level_rp is None else tuple(level_rp))
        return FrameResult(records, lost, reloc, cap_us,
                           [([map_fusion.Sighting(d["t_cap"], d["pos_body"], d["normal_body"], range_trusted=d["range_trusted"],
                                                  reproj_px=d["reproj_px"], area_px=d["area_px"], method=d["method"],
                                                  frame=d["frame"], det=d["det"]) for d in ss], rr) for ss, rr in redo])
