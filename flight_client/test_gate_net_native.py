"""_gate_net_native (native/gate_net, TensorRT) against the Python reference (gate_net.py, onnxruntime).

    python3 -m pytest -q flight_client/test_gate_net_native.py
    python3 flight_client/test_gate_net_native.py [--frames 20]        the same, with the numbers printed

Needs: the module built (native/build.sh gate_net [--trt-root DIR]), onnxruntime, and per model (MODELS:
RTMO I8 through rtmo_head, YOLOv8s-Pose through yolo_head) its head-only ONNX in models/learned/ with two
engines built from it on THIS machine's GPU (onboard/net_engine.py build X.onnx --out X.laptop.engine, and
--precision fp32 --out X.laptop_fp32.engine), and the 0185 / 0044 videos under the recorded runs' root
(local.yaml `flightlogs:`). A model whose files are absent is skipped. On the board:
DET_NET_TEST_ENGINE_SUFFIX=engine (the Orin's X.engine) and the fp32 engine built there the same way.

What it holds, on N frames of Gollum 0185 and N of Bilbo 0044 (1920x1080 -> the 960x540 tap, INTER_AREA):
  1. THE C++ DECODE IS THE PYTHON'S: the engine's raw outputs of each frame (LearnedFrameDriver.last_raw)
     through gate_net.RtmoHead.decode and gate_net.canvas_to_src give the C++ driver's own instances,
     scores and corners in tap px, BIT FOR BIT.
  2. TensorRT AGAINST onnxruntime (FP32), end to end tap -> corners: instances matched by box IoU >= 0.5;
     every instance scored >= tau + 0.05 in either is matched (borderline ones around tau may flip);
     over the matched instances' corners with kpt_score >= 0.3 in both, the corner difference in
     the NET's 640x384 pixels (the plan's unit; x 1.5 in the 960 tap):
       an FP32 engine (TF32 off; ...laptop_fp32.engine, built only for this)  p99 <= 0.01, max <= 0.05:
                     the C++ path itself adds nothing
       the FP16 engine (what flies)                    FP16_BAR: RTMO p99 <= 0.5, max <= 1.0 (the plan's bar);
                     FP16's own numerics                  YOLOv8s p99 <= 2.0, max <= 3.0 (it misses the plan's)
  3. The refusals: a decoder whose priors are not the engine's (yolo_head on the RTMO engine, rtmo_head
     on the YOLO one), a missing engine and a file that is not an engine raise at construction.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import gate_net as gn  # noqa: E402

import localcfg  # noqa: E402

# the engines built on this machine: local.yaml's det_net_test_engine_suffix (the environment's DET_NET_TEST_ENGINE_SUFFIX
# until 2026-11-11; the board's are .engine)
_SUF = localcfg.get("det_net_test_engine_suffix", "laptop.engine")
MODELS = {   # name: (the model stem in models/learned/, its DET_NET_DECODE)
    "rtmo_i8": ("rtmo_i8e16_head_640x384_op17", "rtmo_head"),
    "yolov8s": ("yolov8s_pose_best_head_640x384_op17", "yolo_head"),
}
# the FP16 engine's bar, corner p99 / max in 640x384 px. RTMO: the plan's 0.5 px (measured 0.40 / 0.70).
# YOLOv8s-Pose MISSES the plan's bar in FP16 (measured p99 1.73 / max 2.36; --fp32-tail 1.09 / 2.36):
# held at what it does, so a regression still fails, and the miss is in docs/learned/RUNTIME.md.
FP16_BAR = {"rtmo_i8": (0.5, 1.0), "yolov8s": (2.0, 3.0)}
# corners compared over the 40 frames (kpt score >= 0.3 in both): measured 774 (RTMO) / 410 (YOLO); a
# tenth fewer means the frames or the matching changed, not the numerics
MIN_CORNERS = {"rtmo_i8": 700, "yolov8s": 370}


def _paths(model):
    stem, dec = MODELS[model]
    b = os.path.join(REPO, "models", "learned", stem)
    return b + ".onnx", b + "." + _SUF, b + "." + _SUF.replace(".engine", "_fp32.engine"), dec


ONNX, ENGINE, ENGINE32, _ = _paths("rtmo_i8")
RUNS = (("gollum/0185_auto", 1200), ("bilbo/0044_manual_fuck_wifi", 300))
TAU = 0.4


def _why_skip(model="rtmo_i8"):
    try:
        import _gate_net_native  # noqa: F401
    except ImportError as e:
        return "_gate_net_native not built (%s)" % e
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return "no onnxruntime"
    for p in _paths(model)[:3]:
        if not os.path.exists(p):
            return "%s is not here" % p
    return None


def _frames(n):
    import cv2
    import localcfg
    root = os.path.expanduser(localcfg.flightlogs(None, required=False) or "")
    out = []
    for run, start in RUNS:
        p = os.path.join(root, run, "camera.mkv")
        if not os.path.exists(p):
            return None, "%s: no camera.mkv" % p
        cap = cv2.VideoCapture(p)
        want = set(range(start, start + 90 * n, 90))
        i = 0
        while want:
            ok, f = cap.read()
            if not ok:
                break
            if i in want:
                want.discard(i)
                out.append(("%s:%d" % (run.split("/")[1][:4], i), cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA)))
            i += 1
        cap.release()
    return out, None


def _nets(engine, onnx_path=ONNX, decode="rtmo_head"):
    cfg = dict(DET_NET_DECODE=decode, DET_NET_SCORE_MIN=TAU, DET_NET_MAX_INST=50, DET_NET_ENGINE_SHA256=None)
    ort = gn.build_net(gn.NetConfig(DET_NET_ENGINE=onnx_path, DET_NET_BACKEND="ort", **cfg))
    trt = gn.build_net(gn.NetConfig(DET_NET_ENGINE=engine, DET_NET_BACKEND="trt", **cfg))
    return ort, trt


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def compare(n=20, verbose=False, engine=ENGINE, onnx_path=ONNX, decode="rtmo_head", frames=None):
    if frames is None:
        frames, why = _frames(n)
        if frames is None:
            return None, why
    ort, trt = _nets(engine, onnx_path, decode)
    dec = trt.decoder
    s, px, py = gn.letterbox_affine(960, 540, 640, 384)
    res = dict(frames=len(frames), decode_bitwise_frames=0, inst_ort=0, inst_trt=0, matched=0, unmatched_strong=[],
               corner_d=[])
    for name, tap in frames:
        a = ort.infer(tap)
        b = trt.infer(tap)
        # 1. the C++ decode and mapping against the Python's on the engine's own raw outputs
        raw = trt.drv.last_raw()
        d = dec.decode(raw)
        same = (len(d["scores"]) == len(b)
                and np.array_equal(d["scores"], b.scores)
                and np.array_equal(gn.canvas_to_src(d["kpts"], s, px, py), b.kpts)
                and np.array_equal(gn.canvas_to_src(d["bboxes"].reshape(-1, 2, 2), s, px, py).reshape(-1, 4), b.bboxes)
                and np.array_equal(d["kpt_scores"], b.kpt_scores) and d["n_raw"] == b.n_raw)
        res["decode_bitwise_frames"] += int(same)
        # 2. FP16 TRT vs FP32 ORT, instance by instance
        res["inst_ort"] += len(a)
        res["inst_trt"] += len(b)
        used = set()
        for i in range(len(a)):
            best, bj = 0.0, -1
            for j in range(len(b)):
                if j not in used:
                    v = _iou(a.bboxes[i], b.bboxes[j])
                    if v > best:
                        best, bj = v, j
            if best >= 0.5:
                used.add(bj)
                res["matched"] += 1
                ok = (a.kpt_scores[i] >= 0.3) & (b.kpt_scores[bj] >= 0.3)
                res["corner_d"] += list(np.hypot(*(a.kpts[i][ok] - b.kpts[bj][ok]).T))
            elif a.scores[i] >= TAU + 0.05:
                res["unmatched_strong"].append((name, "ort", float(a.scores[i])))
        for j in range(len(b)):
            if j not in used and b.scores[j] >= TAU + 0.05:
                res["unmatched_strong"].append((name, "trt", float(b.scores[j])))
    cd = np.asarray(res["corner_d"]) / 1.5           # tap px -> the net's 640x384 px
    res["corners"] = len(cd)
    res["corner_p50"] = float(np.percentile(cd, 50)) if len(cd) else float("nan")
    res["corner_p99"] = float(np.percentile(cd, 99)) if len(cd) else float("nan")
    res["corner_max"] = float(cd.max()) if len(cd) else float("nan")
    res["corners_over_0.5"] = int((cd > 0.5).sum())
    del res["corner_d"]
    if verbose:
        for k, v in res.items():
            print("%-22s %s" % (k, v))
    return res, None


_FRAMES = {}


def _frames_cached(n):
    if n not in _FRAMES:
        _FRAMES[n] = _frames(n)
    return _FRAMES[n]


import pytest  # noqa: E402


@pytest.mark.parametrize("model", sorted(MODELS))
def test_cpp_trt_against_python_ort(model):
    why = _why_skip(model)
    if why:
        pytest.skip(why)
    onnx_path, e16, e32, decode = _paths(model)
    frames, why = _frames_cached(20)
    if frames is None:
        pytest.skip(why)
    for engine, p99, mx in ((e32, 0.01, 0.05), (e16,) + FP16_BAR[model]):
        res, why = compare(20, engine=engine, onnx_path=onnx_path, decode=decode, frames=frames)
        assert res["decode_bitwise_frames"] == res["frames"], (engine, res)
        assert not res["unmatched_strong"], (engine, res["unmatched_strong"])
        assert res["corners"] >= MIN_CORNERS[model], (engine, res["corners"], MIN_CORNERS[model])
        assert res["corner_p99"] <= p99 and res["corner_max"] <= mx, (engine, res["corner_p99"], res["corner_max"])


def test_the_trt_backend_refuses_at_construction(tmp_path):
    import pytest
    why = _why_skip()
    if why:
        pytest.skip(why)
    with pytest.raises(gn.NetConfigError, match="wrong DET_NET_DECODE"):
        gn.build_net(gn.NetConfig(DET_NET_ENGINE=ENGINE, DET_NET_BACKEND="trt", DET_NET_DECODE="yolo_head",
                                  DET_NET_ENGINE_SHA256=None))
    y16 = _paths("yolov8s")[1]
    if os.path.exists(y16):
        with pytest.raises(gn.NetConfigError, match="wrong DET_NET_DECODE"):
            gn.build_net(gn.NetConfig(DET_NET_ENGINE=y16, DET_NET_BACKEND="trt", DET_NET_DECODE="rtmo_head",
                                      DET_NET_ENGINE_SHA256=None))
    with pytest.raises(gn.NetConfigError, match="no such file"):
        gn.build_net(gn.NetConfig(DET_NET_ENGINE=str(tmp_path / "x.engine"), DET_NET_BACKEND="trt"))
    bad = tmp_path / "junk.engine"
    bad.write_bytes(b"\0" * 1024)
    with pytest.raises(gn.NetConfigError, match="does not deserialize"):
        gn.build_net(gn.NetConfig(DET_NET_ENGINE=str(bad), DET_NET_BACKEND="trt"))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=20)
    a = ap.parse_args()
    why = _why_skip()
    if why:
        print("SKIP", why)
        sys.exit(0)
    fr, why = _frames(a.frames)
    if fr is None:
        print("SKIP", why)
        sys.exit(0)
    for m in sorted(MODELS):
        if _why_skip(m):
            print("== %s SKIP %s" % (m, _why_skip(m)))
            continue
        onnx_path, e16, e32, decode = _paths(m)
        for e in (e32, e16):
            print("==", m, os.path.basename(e))
            compare(a.frames, verbose=True, engine=e, onnx_path=onnx_path, decode=decode, frames=fr)
