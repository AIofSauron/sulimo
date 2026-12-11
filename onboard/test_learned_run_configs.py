"""The learned mode's run config parses into the run it says: runs/detector/ml_main_net.yaml (the main net's detector block, the
--run-config of the modes ml_gsc and ml).

    python3 -m pytest -q onboard/test_learned_run_configs.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CAND = os.path.join(REPO, "runs", "detector")


def _load(name):
    import yaml
    with open(os.path.join(CAND, name), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# The offline-best preset's detector half (checkpoint 2026-11-05, GPN): its switches live in that one replay config, never in
# the defaults. Its fusion half is gate_map_preset gpn (GSC's partial rows, measured floors, row covariance; seqlib/args.py).
GPN_PARAMS = {"DET_V2_RING_SPAN": True, "DET_NET_AUX_POSE_PUBLISH": False, "DET_V3_EXT_BG_BEHIND": True,
              "DET_V3_EXT_BG_BEHIND_THROUGH": True, "DET_NET_AUX_NEAR_OWNER": True}


def test_offline_best_preset_carries_gpn_and_parses():
    d = _load("ml_main_net.yaml")
    assert d["gate_detector"] == "learned"
    p = d["params"]
    assert {k: p.get(k) for k in GPN_PARAMS} == GPN_PARAMS
    assert p["DET_NET_BACKEND"] == "ort" and p["DET_NET_ENGINE"].endswith(".onnx")
    sys.path[:0] = [os.path.join(REPO, "onboard", "msp"), os.path.join(REPO, "onboard"), os.path.join(REPO, "flight_client")]
    import params
    for k in p:
        params.default(k)                 # every key is a params.yaml key (an unknown one raises)
    from seqlib import args as A
    dests, _, _ = A.run_layer(os.path.join(CAND, "ml_main_net.yaml"), A.build_parser())
    assert dests["gate_detector"] == "learned"
    assert d["gate_map_preset"] == "gpn" and dests["gate_map_preset"] == "gpn"


def test_flight_defaults_keep_the_gpn_fusion_off():
    """The flight defaults keep GPN's fusion off: no preset, no partial rows."""
    sys.path[:0] = [os.path.join(REPO, "onboard", "msp"), os.path.join(REPO, "onboard"), os.path.join(REPO, "flight_client")]
    from seqlib import args as A
    a = A.build_parser().parse_args([])
    assert a.gate_map_preset == "none"
    assert not getattr(a, "gate_map_partial", None)


def test_flight_defaults_keep_the_gpn_switches_off():
    """The defaults keep every GPN detector switch at its flown value."""
    sys.path[:0] = [os.path.join(REPO, "onboard", "msp"), os.path.join(REPO, "onboard"), os.path.join(REPO, "flight_client")]
    import params
    flown = {"DET_V2_RING_SPAN": False, "DET_NET_AUX_POSE_PUBLISH": True, "DET_V3_EXT_BG_BEHIND": False,
             "DET_V3_EXT_BG_BEHIND_THROUGH": False, "DET_NET_AUX_NEAR_OWNER": False}
    assert {k: params.default(k) for k in flown} == flown
