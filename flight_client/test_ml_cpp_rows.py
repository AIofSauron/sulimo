"""test_ml_cpp_rows.py -- tools/replay/ml_cpp_rows.py (the C++ learned detector's rows beside the Python detector's) on a synthetic frame
pair, and the `net` section vision_cfg.py writes into a learned bundle. No GPU, no recording."""
import json
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "tools", "replay"))
sys.path.insert(0, os.path.join(REPO, "tools", "ros2"))

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
import ml_cpp_rows  # noqa: E402


def _row(frame, px, py, pz, method="v2+net+pnp+trusted+outer", trusted=True):
    r = math.sqrt(px * px + py * py + pz * pz)
    return dict(session_id="s", frame_id=frame, camera_frame=frame + 10, t_cap_s=100.0 + frame / 30.0, src="v2", cand_idx=0, published=True,
                out_rank=0, filter_k=0, method=method, range_m=r, az_deg=math.degrees(math.atan2(py, px)),
                el_deg=math.degrees(math.atan2(pz, px)), px=px, py=py, pz=pz, nx=float("nan"), ny=float("nan"), nz=float("nan"),
                reproj_px=0.3, area_px=1000.0, x1=0.0, y1=0.0, x2=1.0, y2=1.0, range_trusted=trusted, reliable=trusted,
                opening_center=True, range_sigma_m=0.1, cov_xx=float("nan"), cov_xy=float("nan"), cov_xz=float("nan"),
                cov_yy=float("nan"), cov_yz=float("nan"), cov_zz=float("nan"), cov_normal_sigma=float("nan"), localize_reason="",
                verdict="gate")


def _json_row(px, py, pz, method="v2+net+pnp+trusted+outer", trusted=1):
    return dict(method=method, pos=[px, py, pz], has_normal=0, normal=[None] * 3, range_trusted=trusted, range_sigma=0.1, reproj_px=0.3,
                area_px=1000.0, opening_center=1, score=0.9, bbox=[0, 0, 1, 1], has_cov=0, cov=[None] * 9, normal_sigma=None)


def test_diff_and_convert(tmp_path):
    ref = pd.DataFrame([_row(0, 8.0, 0.5, -1.0), _row(1, 7.9, 0.5, -1.0), _row(2, 7.8, 0.4, -1.0)])
    ref_path = tmp_path / "run.parquet"
    ref.to_parquet(ref_path)
    pd.DataFrame(dict(frame_id=[0, 1, 2], camera_frame=[10, 11, 12], t_cap_s=[100.0, 100.0 + 1 / 30, 100.0 + 2 / 30])).to_parquet(
        tmp_path / "run.frames.parquet")
    jl = tmp_path / "cpp.jsonl"
    with open(jl, "w") as f:
        f.write(json.dumps(dict(engine="e", net="n")) + "\n")
        f.write(json.dumps(dict(k=0, rows=[_json_row(8.0, 0.5, -1.0)])) + "\n")
        f.write(json.dumps(dict(k=1, rows=[_json_row(7.9, 0.5, -1.0), _json_row(20.0, 5.0, 0.0, trusted=0)])) + "\n")
        f.write(json.dumps(dict(k=2, rows=[_json_row(7.8, 0.4, -1.0, trusted=0)])) + "\n")
    res = ml_cpp_rows.diff(str(jl), str(ref_path), verbose=False)
    assert res["frames"] == 3 and res["matched"] == 3 and res["only_cpp"] == 1 and res["only_py"] == 0
    assert res["trusted_flip"] == 1 and res["method_diff"] == 0
    assert res["pos_delta_m"]["max"] == pytest.approx(0.0, abs=1e-12)
    out = tmp_path / "out"
    ml_cpp_rows.convert(str(jl), str(ref_path), str(out))
    got = pd.read_parquet(out / "run.parquet")
    assert list(got.columns) == list(ref.columns) and len(got) == 4
    assert set(got.frame_id) == {0, 1, 2} and got.published.all()
    assert got.t_cap_s.iloc[0] == pytest.approx(100.0)


def test_vision_cfg_net_section():
    """tools/ros2/vision_cfg.py: a V1pV2 bundle has no net section, a learned one carries gate_net.NetConfig as resolved."""
    src = open(os.path.join(REPO, "tools", "ros2", "vision_cfg.py"), encoding="utf-8").read()
    assert 'net = None' in src and 'if mode == "learned":' in src
    for k in ("engine", "backend", "decode", "input_w", "input_h", "score_min", "nms_iou", "max_inst", "corner_conf", "fallback",
              "require_gate", "bearing_min_score", "trust_side_frac", "gap_fill_v2", "stacked_rigid", "aux_onboard"):
        assert "%s=" % k in src, k
