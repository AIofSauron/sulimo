#!/usr/bin/env python3
"""The gate detector's configuration for the ROS detector node: the dicts the flown bindings are
handed (gate_native.config, gate_v2_native.config, the publish and frame dicts of stage 4), read
from the Python modules once and written into the bundle (tools/ros2/bundle.py, `vision`).

The detector's modules read their parameters at import, and the vision worker's parameters are
not the flight process's: it gets the flight's layers plus DET_CALIB_FRAME_W, the tap width the
intrinsics scale to (start_sequence._worker_params). So this runs as the worker does, in an
interpreter of its own that applies those rows before it imports anything:

    echo '<params.export() rows as JSON>' | python3 -s tools/ros2/vision_cfg.py

and prints the configuration as JSON. `build()` is the same for a process that already holds the
worker's parameters (flight_client/test_frame_driver_native.py).
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in ("onboard/msp", "onboard", "flight_client"):
    _q = os.path.join(REPO, _p)
    if _q not in sys.path:
        sys.path.insert(0, _q)


def build(det=None):
    """gv2::DriverConfig's dictionary (native/detector_v2/frame_driver_load.hpp) from the detector
    modules as this process loaded them. `det`: the GateDetector whose instance thresholds are
    read (default: the one the vision worker builds, GateDetector(backend="hsv"))."""
    import params
    import camera_model as cm
    import gate_detector as gd
    import gate_native
    import gate_v2_native as v2n
    if det is None:
        # `learned`: the bundle only needs the detector's thresholds, not a net (the C++ node loads the engine): the publisher guard
        # gate_net.make_net_publisher uses keeps GateDetector from building a LearnedStage (and onnxruntime / TensorRT) here
        gd._NET_PUBLISHER_BUILD[0] = True
        try:
            det = gd.GateDetector(backend="hsv")
        finally:
            gd._NET_PUBLISHER_BUILD[0] = False
    if not getattr(det, "native", False) or not params.get("DET_V2_NATIVE", live=True):
        raise SystemExit("vision_cfg: the ROS detector node is the C++ detector: --native detector or both")
    mode = gd.detector_mode()
    if mode not in ("V1pV2", "learned"):
        raise SystemExit(f"vision_cfg: the ROS detector node flies --gate-detector V1pV2 (what flew 0185); this is {mode}")
    # `learned`: ml_detector_node (C++, TensorRT; native/detector_v2/net_stage.hpp) runs the net and v2's publish chain on these same
    # dicts, plus the `net` section below (gate_net.NetConfig as resolved: defaults and the run's overrides).

    def core(dist, lcfg=None):
        d = v2n.config(gd.CAMERA_MATRIX, dist, 0, 0, lcfg=lcfg)       # the size is the first frame's
        del d["img_w"], d["img_h"]
        return d

    # the replay / worker path's own FrameConfig (one copy: the V3 arms in it reach the node too)
    frame = gate_native.frame_config(det, gd)
    cal = os.path.basename(os.path.dirname(str(gd.CALIB_SOURCE))) if gd.CALIB_SOURCE else "SIM PINHOLE"
    pose_cov = None
    pc_file = params.get("POSE_COV_NOISE_FILE", live=True)
    if pc_file:                                           # --gate-map-pose-cov: the C++ annotator (native/detector_v2/pose_cov.cpp)
        import pose_uncertainty as pu
        pose_cov = pu.native_config(pu.from_noise_file(pc_file))
    net = None
    if mode == "learned":
        import gate_net
        nc = gate_net.NetConfig()
        net = dict(engine=None if not nc.engine else str(nc.engine), backend=str(nc.backend), decode=str(nc.decode),
                   input_w=int(nc.input_wh[0]), input_h=int(nc.input_wh[1]), score_min=float(nc.score_min), nms_iou=float(nc.nms_iou),
                   max_inst=int(nc.max_inst), corner_conf=float(nc.corner_conf), border_px=float(nc.border_px), fallback=str(nc.fallback),
                   require_gate=bool(nc.require_gate), bearing_min_score=float(nc.bearing_min_score),
                   trust_side_frac=float(nc.trust_side_frac), gap_fill_v2=bool(nc.gap_fill_v2),
                   stacked_rigid=bool(gd.NET_STACKED_RIGID), aux_onboard=bool(nc.aux_onboard),
                   # the working width / the calibration's: the corner refiner's half-pixel term, 0.5 (1 - frame_scale) tap px (net_refine)
                   frame_scale=float(gd.FRAME_SCALE))
    return dict(
        mode=mode, pose_cov=pose_cov, net=net,
        # GateDetector._v2_detect's core (gate_detector's K and distortion), judge_all's (the
        # cache's default distortion: the same core when the two keys agree), and the filter's own
        detect=core(gd.DIST_COEFFS), judge=core(cm.DIST_COEFFS), filter=core(cm.DIST_COEFFS, lcfg=gd.localize_config()),
        judge_shares_detect=v2n._hashable(gd.DIST_COEFFS) == v2n._hashable(cm.DIST_COEFFS),
        publish=det._publish_cfg(), frame=frame, classical=gate_native.config(gd), inst=list(det._inst()),
        v2_observe_budget_ms=float(gd.DET_V2_OBSERVE_BUDGET_MS), gpu=bool(params.get("DET_V2_GPU", live=True)),
        rs_correct=bool(params.get("DET_RS_CORRECT", live=True)),
        # --gate-upright (gate_upright.py): the node makes each frame's Upright from its level_rp and
        # the mount's tilt, as vision_proc does with gate_detector.upright_for
        upright=str(gd.GATE_UPRIGHT), camera_tilt_rad=float(gd.CAMERA_TILT),
        rs_readout_s=float(params.get("DET_RS_READOUT_MS", live=True)) * 1e-3,
        # DET_V3_STACKED_RIGID: gate 9 as one rigid object (native/detector_v2/stack_stage.hpp); default off
        stack_rigid=__import__("gate_nine_stage").stage_dict(gd),
        info=[f"gate detector: calibration {cal}, fx {gd.FX:.0f} px at {gd.IMG_W}x{gd.IMG_H}, mount tilt "
              f"{math.degrees(gd.CAMERA_TILT):+.1f} deg, camera ({gd.CAM_OFFSET_BODY[0]:.3f}, {gd.CAM_OFFSET_BODY[1]:.3f}, "
              f"{gd.CAM_OFFSET_BODY[2]:.3f}) m from the CG (body fwd/right/down; added to every fix), gate outer "
              f"{gd.GATE_OUTER_SIZE_M:.5f} m / opening {gd.GATE_INNER_SIZE_M:.5f} m (the detector node, C++)",
              "gate detector: mode %s, DET_VERIFIED_ONLY %s, localize filter %s"
              % (mode, "ON (the publish gate)" if gd.DET_VERIFIED_ONLY else "OFF -- every v2 candidate is published",
                 gd.localize_filter_state())]
             # the V3 arms as the modules hold them, the worker's own line (seqlib.core_cfg.v3_arms);
             # none when every arm is at its default (V1pV2 as flown)
             + [("gate detector: " + x) for x in [__import__("seqlib.core_cfg").core_cfg.v3_arms(gd)] if x])


def plain(x):
    """numpy and tuples down to JSON's types (bundle._plain's rule for the floats)."""
    import numpy as np
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [plain(v) for v in (x.tolist() if isinstance(x, np.ndarray) else x)]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if math.isnan(x):
            return ".nan"
        if math.isinf(x):
            return ".inf" if x > 0 else "-.inf"
        return x
    if x is None or isinstance(x, str):
        return x
    return str(x)


def main():
    rows = json.load(sys.stdin)
    import params
    params.apply_export(rows)                 # first, as vision_proc.worker does
    out = plain(build())
    # the worker's parameter rows: learned_detector_node.py applies them, as vision_proc.worker does, and gsc_node reads its camera
    # from them (GSC runs beside the C++ detector too, detector_mode v3_gsc); the C++ detector reads the sections above
    out["worker_params"] = rows
    json.dump(out, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
