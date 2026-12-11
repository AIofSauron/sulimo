"""What the configuration bundle (tools/ros2/bundle.py, vision_cfg.py) takes from the Python flight program, in a module that
imports no compiled module and not the program.

`sequencer(a)`, `guidance(a)` and `fusion(a)` are the typed configurations the C++ cores are handed, from the resolved options
(seqlib.args.parse_args). They were `config(a)` in seqlib/native_seq.py, native_guidance.py and native_fusion.py, and `v3_arms`
was in vision_proc.py; the bodies are unchanged (2026-12-08) and each of those files imports its own back.
"""
import math

import params

# options whose text the events carry as Python's str() of them
TEXT_OPTIONS = ("max_tilt_deg", "fence_up", "ceiling_margin_m", "course_corridor_m", "settle_rate",
                "gate_map_init_gate", "min_cell_v", "hover_throttle", "alt_ki_level", "alt_i_max", "min_imu_hz",
                "spawn_yaw_deg")


def sequencer(a):
    """The sequencer's typed configuration from the resolved options (the design's "Python resolves
    every layer and hands each C++ module a typed config struct")."""
    d = {k: getattr(a, k) for k in (
        "dry_run", "bench", "no_override_check", "no_start_pose_check", "fake", "law", "fc_mode", "gate_source",
        "course_lost", "circle_mode", "watch", "idle_throttle", "liftoff_throttle", "hover_throttle", "ramp_s",
        "settle_rate", "hover_v_ref", "hover_v_tau_s", "hover_v_exp", "moved_dps", "moved_mps2", "level_tol_deg",
        "engage_hold_s", "pad_tol_m", "gate_acquire_s", "pad_pitch_frames", "gate_latch_k", "liftoff_m",
        "liftoff_mps", "hover_alt", "climb_mps", "descent_mps", "takeoff_timeout_s", "touchdown_m", "hover_s",
        "hover_timeout_s", "land_timeout_s", "hover_step_s", "stop_delay_s", "gate_hold_m", "gate_hold_s",
        "gate_transit_m", "gate_transit_mps", "gate_turn_deg", "gate_rehover_s", "gate_settle_timeout_s",
        "gate_timeout_s", "circle_radius", "circle_timeout_x", "course_lost_after_s", "course_lost_max_s",
        "course_lost_land_s", "course_timeout_s", "course_lost_resume_k", "max_tilt_deg", "max_tilt_persist_s", "stall_s",
        "max_flight_s", "min_cell_v", "fence_up", "fence_xy", "ceiling_margin_m", "sigma_p_max",
        "course_corridor_m", "v_cap", "v_cap_factor", "course_cruise", "v_cap_s", "loop_hz", "preflight_every_s",
        "mask_check", "camera", "native", "native_cuda", "pid_profile", "min_free_gb", "min_imu_hz",
        "hover_throttle_is_guess", "fence_margin_m", "fence_back_m", "fence_up_margin_m")}
    d["cells_pinned"] = int(a.cells)
    d["gate_map_init_gate"] = bool(a.gate_map_init_gate)
    d["sysid_arm"] = bool(a.sysid_arm)
    d["hover_alt_steps"] = [float(z) for z in (a.hover_alt_steps or ())]
    d["fence_box"] = None if a.fence_box is None else [float(x) for x in a.fence_box]
    d["text"] = {k: str(getattr(a, k)) for k in TEXT_OPTIONS}
    d["text"]["hover_alt_steps"] = str(list(a.hover_alt_steps or ()))
    # the `pad camera height` check: its answer is known when the options are
    d["pad_camera_height_check"] = a.gate_source != "none" and a.camera_pitch == "pad"
    d["pad_camera_height_ok"] = a.pad_camera_height is not None
    d["text"]["pad_camera_height"] = ""
    if d["pad_camera_height_check"]:
        import camera_model
        h = a.pad_camera_height
        d["text"]["pad_camera_height"] = (
            f"{h} m, the camera's pitch measured on the pad" if h is not None else
            f"no pad_camera_height_m in {camera_model.DET_CALIB_JSON}: tape the lens above the floor "
            "(calibration/README.md 10b), or --camera-pitch file")
    return d


def guidance(a):
    signs = tuple(float(x) for x in a.stick_signs)
    se3_slew = float(getattr(a, "course_se3_thr_slew", 0.0) or 0.0)
    return dict(angle=a.fc_mode == "angle", att_source_fc=a.att_source == "fc", level_limit_deg=float(a.level_limit_deg),
                stick_signs=(signs + (1.0, 1.0, 1.0))[:3], idle_throttle=float(a.idle_throttle),
                max_throttle=float(a.max_throttle), thr_slew=float(a.thr_slew),
                **({"course_se3_thr_slew": se3_slew} if se3_slew > 0.0 else {}),
                fake_course_raise_s=float(a.fake_course_raise_s),
                course_lost_yaw_span_deg=float(a.course_lost_yaw_span_deg),
                course_lost_yaw_dps=float(a.course_lost_yaw_dps), course_lost_max_s=float(a.course_lost_max_s),
                course_lost_resume_k=int(a.course_lost_resume_k), course_ki_xy=float(a.course_ki_xy),
                course_ki_z=float(a.course_ki_z), course_thrust_exp=float(getattr(a, "course_thrust_exp", 1.0)),
                # --course-law ohio's throttle_curve: the FC's throttle path from its dump (None: the map above)
                fc_throttle=_fc_throttle(a))


def _fc_throttle(a):
    from seqlib.link import fc_throttle_path
    p = fc_throttle_path(a)
    return None if p is None else p.as_dict()


def fusion(a):
    import camera_model
    extra = {}
    if getattr(a, "pad_max_reproj_px", None) is not None:      # the simulator's pad bar (estimator_node reads it; absent: 1.0)
        extra["pad_max_reproj_px"] = float(a.pad_max_reproj_px)
    if getattr(a, "camera_tilt_planned_deg", None) is not None:   # the pad's planned-tilt check (absent: none; a bundle without it is unchanged)
        from seqlib import tilt_tables
        cdef = getattr(a, "course_def", None)          # the run's course's tables (seqlib/course.py); PQ1's are the global manifest
        if cdef is not None:
            from seqlib import course
            man = course.manifest(cdef)
        else:
            man = tilt_tables.load()
        tl = sorted(tilt_tables.available(man)) or sorted(float(e["tilt_deg"]) for e in (man.get("paced") or {}).values())
        extra.update(pad_tilt_planned_deg=float(a.camera_tilt_planned_deg), pad_tilt_tol_deg=float(a.pad_tilt_tol_deg),
                     pad_tilt_step_deg=float(man["step_deg"]), pad_tilt_lo_deg=float(tl[0]), pad_tilt_hi_deg=float(tl[-1]),
                     pad_tilt_pattern=str(man["pattern"]))
    return dict(**extra, init_gate=str(a.gate_map_init_gate) if a.gate_map_init_gate else "",
                camera_pitch_pad=a.camera_pitch == "pad", no_start_pose_check=bool(a.no_start_pose_check),
                reloc_snap=a.gate_map_reloc == "snap", pad_pitch_frames=int(a.pad_pitch_frames),
                gate_latch_k=int(a.gate_latch_k), pad_pitch_max_deg=float(a.pad_pitch_max_deg),
                pad_pitch_iqr_deg=float(a.pad_pitch_iqr_deg), pad_pitch_mount_deg=float(a.pad_pitch_mount_deg),
                pad_camera_height=0.0 if a.pad_camera_height is None else float(a.pad_camera_height),
                camera_tilt_rad=float(camera_model.CAMERA_TILT_RAD), start_max_back_m=float(a.start_max_back_m),
                start_max_ne_m=float(a.start_max_ne_m), start_max_d_m=float(a.start_max_d_m),
                start_max_heading_deg=float(a.start_max_heading_deg), gate_lost_s=float(a.gate_lost_s), pad_max_range_m=float(a.pad_max_range_m))


def v3_arms(gd):
    """The V3 candidate's arms as the LOADED modules hold them (2026-10-13): gate_detector's
    import-time constants, and what the C++ v2 core is actually handed (gate_v2_native's segment
    and localize dicts). start_sequence prints the same arms from the parameters
    (detector_presets.arms_line); the two lines agreeing is the check that the worker got them.
    "" when every arm is at params.yaml's default (V1pV2 as flown: its line is the one it was)."""
    import detector_presets
    if not detector_presets.arms_moved(lambda k: params.get(k, live=True), params.default):
        return ""
    seg, guard = "C++ v2 off", "C++ v2 off"
    if params.get("DET_V2_NATIVE", live=True):
        try:
            import gate_v2_native as v2n
            seg = "on" if v2n._seg_cpp_only().get("chroma_shade") else "off"
            guard = "on" if params.get("DET_V3_FILTER_COLOUR_GUARD_FIX", live=True) else "off"
        except Exception as e:                    # noqa: BLE001  printed, never fatal here
            seg = guard = "UNREAD (%s)" % e
    pd = bool(getattr(gd, "V3_PARTIAL_DIM", False))
    onoff = lambda k: "on" if bool(getattr(gd, k, False)) else "off"   # noqa: E731
    return ("V3 arms in the modules: chroma segmentation %s, colour-guard fix %s, merge IoU %g, "
            "min confirmed %s, dim-ring partial %s, loose-fit yield %s, levelled partial %s, clipped-gate centre %s, "
            "partial edge ends %s, partial range conditioning %s, exposure normalisation %s"
            % (seg, guard, float(getattr(gd, "MERGE_IOU", float("nan"))),
               getattr(gd, "DET_V2_FILTER_MIN_CONFIRMED", "?"),
               ("on (grow %g, max off %g deg)" % (float(gd.V3_PARTIAL_DIM_GROW),
                                                 math.degrees(math.acos(float(gd.V3_PARTIAL_DIM_COS_MAX_OFF)))))
               if pd else "off",
               ("on (%g px)" % float(gd.V3_LOOSE_FIT_PX)) if bool(getattr(gd, "V3_LOOSE_FIT_YIELDS", False)) else "off",
               onoff("V3_PARTIAL_UPRIGHT"), onoff("V3_SUBSET_CENTRE"),
               ("on (%g of the span)" % float(gd.V3_PARTIAL_EDGE_ENDS_MAX))
               if bool(getattr(gd, "V3_PARTIAL_EDGE_ENDS", False)) else "off",
               ("on (end %g px, bar %g of the range)" % (float(gd.V3_PARTIAL_RANGE_LINE_END_PX),
                                                       float(gd.V3_PARTIAL_RANGE_SIGMA_MAX)))
               if bool(getattr(gd, "V3_PARTIAL_RANGE_CONDITIONING", False)) else "off",
               ("on (%s, ref %g, sigma %g px, above %g, below %g)" % (
                   gd.V3_EXPOSURE_NORM_MODE, float(gd.V3_EXPOSURE_NORM_REF), float(gd.V3_EXPOSURE_NORM_SIGMA_PX),
                   float(gd.V3_EXPOSURE_NORM_ABOVE), float(gd.V3_EXPOSURE_NORM_BELOW)))
               if bool(getattr(gd, "V3_EXPOSURE_NORM", False)) else "off"))
