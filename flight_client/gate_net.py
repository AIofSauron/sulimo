"""The learned gate-corner detector at runtime: `--gate-detector learned`.

    tap (960x540 BGR) -> letterbox to the graph's input (640x384: s = 2/3, pad_y 12, border 114)
      -> the model (BACKENDS: `ort` = onnxruntime on the CPU, this file, the reference;
                    `trt` = TensorRT through native/gate_net's _gate_net_native, the board)
      -> decode (DECODERS: tau, greedy NMS, top-k; the graph's raw priors or mmdeploy's NMS'd rows)
      -> up to DET_NET_MAX_INST instances, each 8 corners + per-corner confidence in TAP pixels
         (x960 = (x640 - pad_x) / s, y960 = (y640 - pad_y) / s; at 640x384: 1.5 x, 1.5 (y - 12))
      -> gate_corners(): v2's own GateCorners -- a corner >= DET_NET_CORNER_CONF is present at vis 2,
         src 'net'; the candidate is the instance's own geometry (cand_for); the pose is v2's
         step 4 in C++ (CornerExtractor::pose_stage through NativeV2.pose_stage: the subset PnP,
         leave-one-out, the trust test) -- exactly tools/learned/eval/pose_stage.py's path
      -> the SAME publish chain v2's candidates take on the flight path, unchanged: the verdict
         (judge_all), the localize filter, DET_VERIFIED_ONLY, the cap (GateDetector._v2_published,
         in C++ under --native-det) and the far bound, on a detector instance of the net's own
         (its own localize-filter tracks: gate_detector.make_net_publisher)
      -> per frame, FALLBACKS decides whether the classical V1pV2 (whatever V3 params are layered on
         it, runs/archive/learned.yaml) runs on the same frame INSTEAD of the net's sightings, or
         (`merge`) whether the classical cascade runs on EVERY frame with the net's sightings merged
         into it per blob, the rule V1pV2 merges v2's by
      -> the learned mode's own publish rules (DET_NET_REQUIRE_GATE, DET_NET_BEARING_MIN_SCORE,
         DET_NET_TRUST_SIDE_FRAC; all off by default = the mode as it was), on the net's rows only;
         DET_NET_GAP_FILL_V2 (gap only, off by default): V1pV2's ranged v2 rows also fill a blob the net saw unranged
      -> map_fusion / ESKF, unchanged.

Model: RTMO-t (arXiv:2312.07526), fine-tuned from OpenMMLab's body7 checkpoint with MMPose. Sources: docs/references.md.

Nothing downstream of the corners is re-implemented here: the net's GateCorners go through the code
that publishes v2's. What this module adds is the model, its decode, the corner -> GateCorners
step, the fallback decision and the `netdet` record (one per frame, start_sequence's topic).

REFUSALS ARE AT CONSTRUCTION (LearnedStage, built when the GateDetector is: on the board that is
PREFLIGHT's `learned detector` check, then the worker): no DET_NET_ENGINE, a missing file, a sha256
that does not match DET_NET_ENGINE_SHA256 (or the engine's sidecar), an unknown backend / decoder /
fallback, a decoder the backend cannot run, graph shapes the decoder does not expect, the native
module absent for `trt`, a TensorRT version other than the one the engine was built by, a model whose
sidecar names no known label_pixel_convention (corner-aligned-v1: its keypoints are shifted -1/3 canvas px,
pixel-centre: not). Never a silent classical.

    python3 flight_client/gate_net.py selftest [--n 200] [--frame tap.png] [--params-file F] [--param K=V]
        PREFLIGHT's self-test, one JSON line: the model built (every refusal above), N timed
        inferences tap -> corners (p50 / p99 against DET_NET_LAT_P99_MS), the instances on --frame.
"""
import hashlib
import json
import math
import os
import sys
import time
from types import MappingProxyType
from abc import ABC, abstractmethod

import numpy as np

import params
import head_temperature as _ht

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PAD_VALUE = 114.0
N_KPT = 8

# netdet, start_sequence's per-frame topic in learned mode (and native/logging/topics.hpp):
#   frame       the learned stage's frame counter        used   'net' | 'fallback' | 'merge' | 'gap' (whose sightings went out)
#   n_raw       priors / rows above tau before NMS      n_inst   instances after NMS and the cap
#   n_corners   present corners over all instances      n_pose   instances with a pose v2 trusts
#   n_net_pub   the net's sightings past the publish gate (computed on every frame, fallback or not)
#   n_pub       what the frame published (the net's or the fallback's)
#   top_score   the best instance score (NaN: none)
#   net_ms      tap -> instances (letterbox, inference, decode)   pose_ms  instances -> the net's sightings
#   fallback_ms the classical V1pV2 on this frame (0: not run)    engine   the model's sha256, 8 hex
NETDET_FIELDS = ("frame", "used", "n_raw", "n_inst", "n_corners", "n_pose", "n_net_pub", "n_pub",
                 "top_score", "net_ms", "pose_ms", "fallback_ms", "engine")


NET_METHOD = "v2+net+"    # the method prefix of a sighting the net made (LearnedStage.observe)


class NetConfigError(ValueError):
    """The learned mode cannot be built as configured (PREFLIGHT's refusal)."""


# ------------------------------------------------------------------ geometry ----------
def letterbox_affine(src_w, src_h, net_w, net_h):
    """(s, pad_x, pad_y): canvas = s * src + pad. MMPose BottomupResize 'fit' -- the training
    pipeline's -- as one affine: 960x540 -> 640x384 is (2/3, 0, 12)."""
    s = min(net_w / float(src_w), net_h / float(src_h))
    return s, (net_w - src_w * s) / 2.0, (net_h - src_h * s) / 2.0


def letterbox(img, net_w, net_h):
    """The canvas: one cv2.warpAffine, INTER_LINEAR, border 114, BGR (no colour conversion)."""
    import cv2
    h0, w0 = img.shape[:2]
    s, px, py = letterbox_affine(w0, h0, net_w, net_h)
    M = np.array([[s, 0.0, px], [0.0, s, py]], np.float32)
    return cv2.warpAffine(img, M, (int(net_w), int(net_h)), flags=cv2.INTER_LINEAR,
                          borderValue=(PAD_VALUE, PAD_VALUE, PAD_VALUE))


def letterbox_960(tap):
    """The board's case: the 960x540 tap to 640x384."""
    return letterbox(tap, 640, 384)


def canvas_to_src(p, s, px, py):
    """(..., 2) canvas pixels -> source pixels, float64 (the inverse of letterbox_affine)."""
    p = np.asarray(p, np.float64)
    return np.stack([(p[..., 0] - px) / s, (p[..., 1] - py) / s], axis=-1)


def src_to_canvas(p, s, px, py):
    p = np.asarray(p, np.float64)
    return np.stack([p[..., 0] * s + px, p[..., 1] * s + py], axis=-1)


# ------------------------------------------------------------------ decoders ----------
def nms(boxes, scores, thr):
    """Greedy NMS: descending score (stable: ties keep prior order), IoU on xyxy with no +1,
    inter / max(A + B - inter, 1e-12), a box suppressed when IoU > thr. The C++ decode
    (native/gate_net/net_decode.cpp) is this, line for line."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    area = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        ix = np.maximum(0.0, np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0]))
        iy = np.maximum(0.0, np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1]))
        inter = ix * iy
        iou = inter / np.maximum(area[i] + area[rest] - inter, 1e-12)
        order = rest[iou <= thr]
    return np.array(keep, np.int64)


class NetDecoder(ABC):
    """The graph's outputs -> instances on the canvas, highest score first:
    dict(scores (n,), bboxes (n, 4) xyxy, kpts (n, 8, 2), kpt_scores (n, 8), n_raw)."""
    name = None
    outputs = ()
    backends = ("ort", "trt")

    def __init__(self, score_min, nms_iou, max_inst):
        self.score_min, self.nms_iou, self.max_inst = float(score_min), float(nms_iou), int(max_inst)

    @abstractmethod
    def check_shapes(self, shapes, input_wh):
        """Raise NetConfigError unless `shapes` ({output name: shape}) is this decoder's graph."""

    @abstractmethod
    def decode(self, outs):
        """{output name: array} -> the instance dict."""

    def n_priors(self, input_wh):
        return 0

    @staticmethod
    def _pack(scores, bboxes, kpts, kc, n_raw):
        return dict(scores=np.asarray(scores, np.float64), bboxes=np.asarray(bboxes, np.float64).reshape(-1, 4),
                    kpts=np.asarray(kpts, np.float64).reshape(-1, N_KPT, 2),
                    kpt_scores=np.asarray(kc, np.float64).reshape(-1, N_KPT), n_raw=int(n_raw))


class _HeadOnly(NetDecoder):
    """A head-only graph: every prior/anchor, no threshold, no NMS. The decode keeps score > tau
    (compared in float32, as the scores are), greedy NMS, then the cap."""
    outputs = ("scores", "bboxes", "kpts", "kpt_scores")
    strides = ()

    def n_priors(self, input_wh):
        w, h = input_wh
        return int(sum((w // s) * (h // s) for s in self.strides))

    def check_shapes(self, shapes, input_wh):
        missing = [o for o in self.outputs if o not in shapes]
        if missing:
            raise NetConfigError("decoder %s: the graph has no output(s) %s (it has %s)"
                                 % (self.name, missing, sorted(shapes)))
        n = self.n_priors(input_wh)
        if "anchor_idx" in shapes:
            # a top-K graph (tools/learned/export/topk_head.py): the K best anchors in ascending anchor order, so this decode (its
            # stable sort included) keeps the full graph's instances whenever no anchor above tau is outside the K
            k = int(shapes["anchor_idx"][-1])
            if tuple(int(x) for x in shapes["anchor_idx"]) != (1, k) or not 0 < k <= n:
                raise NetConfigError("decoder %s: a top-K graph needs anchor_idx (1, K), 0 < K <= %d; it is %s"
                                     % (self.name, n, tuple(shapes["anchor_idx"])))
            n = k
        want = dict(scores=(1, n), bboxes=(1, n, 4), kpts=(1, n, N_KPT, 2), kpt_scores=(1, n, N_KPT))
        for k, v in want.items():
            if tuple(int(x) for x in shapes[k]) != v:
                raise NetConfigError("decoder %s at %dx%d: output %s is %s, expected %s (strides %s) -- "
                                     "the wrong DET_NET_DECODE for this model, or the wrong input size"
                                     % (self.name, input_wh[0], input_wh[1], k, tuple(shapes[k]), v, self.strides))

    def decode(self, outs):
        sc = np.asarray(outs["scores"], np.float32).reshape(-1)
        m = sc > np.float32(self.score_min)
        n_raw = int(m.sum())
        boxes = np.asarray(outs["bboxes"], np.float32).reshape(-1, 4)[m]
        kp = np.asarray(outs["kpts"], np.float32).reshape(-1, N_KPT, 2)[m]
        kc = np.asarray(outs["kpt_scores"], np.float32).reshape(-1, N_KPT)[m]
        s = sc[m]
        keep = nms(boxes.astype(np.float64), s.astype(np.float64), self.nms_iou)[: self.max_inst]
        return self._pack(s[keep], boxes[keep], kp[keep], kc[keep], n_raw)


class RtmoHead(_HeadOnly):
    """RTMO-t head-only (tools/learned/export/export_rtmo_head_only.py): 1200 priors at 640x384."""
    name = "rtmo_head"
    strides = (16, 32)


class YoloHead(_HeadOnly):
    """YOLOv8-Pose head-only (the yolo branch's train_yolo_pose/export_onnx.py): 5040 anchors at
    640x384, the same four outputs and units (sigmoid scores, input pixels)."""
    name = "yolo_head"
    strides = (8, 16, 32)


class RtmoOrt(NetDecoder):
    """mmdeploy's ORT flavour: `dets` (1, n, 5) and `keypoints` (1, n, 8, 3), NMS inside the graph
    (score 0.1, IoU 0.65, top 50 at export). With fewer than 50 rows the graph appends ONE spurious
    row (prior 1199, gathered with the -1 pad index; I1a), always last: dropped. Then score > tau
    and the cap; the graph's own NMS IoU is the one that applies. The ort backend only: TensorRT has
    no mmdeploy NMS plugin on JetPack 6.2 (export the head-only graph)."""
    name = "rtmo_ort"
    outputs = ("dets", "keypoints")
    backends = ("ort",)
    TOP_K = 50

    def check_shapes(self, shapes, input_wh):
        if not all(o in shapes for o in self.outputs):
            raise NetConfigError("decoder rtmo_ort: the graph has outputs %s, not dets/keypoints" % sorted(shapes))
        d, k = shapes["dets"], shapes["keypoints"]
        if len(d) != 3 or d[-1] != 5 or len(k) != 4 or tuple(k[-2:]) != (N_KPT, 3):
            raise NetConfigError("decoder rtmo_ort: dets %s / keypoints %s are not (1, n, 5) / (1, n, 8, 3)" % (d, k))

    def decode(self, outs):
        d = np.asarray(outs["dets"])[0]
        k = np.asarray(outs["keypoints"])[0]
        if 0 < len(d) < self.TOP_K:
            d, k = d[:-1], k[:-1]
        sc = d[:, 4].astype(np.float32)
        m = sc > np.float32(self.score_min)
        idx = np.nonzero(m)[0]
        idx = idx[np.argsort(-sc[idx], kind="stable")][: self.max_inst]
        return self._pack(sc[idx], d[idx, :4], k[idx, :, :2], k[idx, :, 2], int(m.sum()))


DCC_MAGIC = b"AIGPDCC1"


def read_dcc(path):
    """A stage-D DCC weights file (native/gate_net/dcc_cpu.hpp's format; tools/learned/export/dcc_cpu.py write_dcc) ->
    {name: float32 array or str}."""
    import struct
    with open(path, "rb") as fh:
        b = fh.read()
    if b[:8] != DCC_MAGIC:
        raise NetConfigError("%s: not an AIGPDCC1 file" % path)
    ver, n = struct.unpack_from("<II", b, 8)
    if ver != 1:
        raise NetConfigError("%s: version %d, not 1" % (path, ver))
    o, out = 16, {}
    for _ in range(n):
        kind, nl = struct.unpack_from("<II", b, o)
        o += 8
        name = b[o:o + nl].decode()
        o += nl
        if kind == 1:
            (sl,) = struct.unpack_from("<I", b, o)
            out[name] = b[o + 4:o + 4 + sl].decode()
            o += 4 + sl
        elif kind == 0:
            (nd,) = struct.unpack_from("<I", b, o)
            dims = struct.unpack_from("<%dI" % nd, b, o + 4)
            o += 4 + 4 * nd
            cnt = int(np.prod(dims)) if nd else 1
            out[name] = np.frombuffer(b, "<f4", cnt, o).reshape(dims).copy()
            o += 4 * cnt
        else:
            raise NetConfigError("%s: record kind %d" % (path, kind))
    return out


def dcc_forward(w, pose, box, anchor):
    """The RTMO head's DCC in its switch_to_deploy form (mmpose rtmo_head.py DCC._convert_forward_test), in float64, as written
    there (no rewrite): the reference the C++ (native/gate_net/dcc_cpu.cpp, which reorders two products) is held to.
    pose (n, P), box (n, 4) xyxy canvas px, anchor (n,) prior indices -> (n, 8, 2) canvas px."""
    f = lambda k: np.asarray(w[k], np.float64)  # noqa: E731
    pose = np.asarray(pose, np.float64).reshape(len(anchor), -1)
    box = np.asarray(box, np.float64).reshape(-1, 4)
    K, S = w["beta_q"].shape
    x = pose @ f("p2k_w").T + f("p2k_b")
    x = x.reshape(len(pose), K, -1)                                   # (n, K, C)
    nrm = np.maximum(np.linalg.norm(x, axis=-1, keepdims=True) * f("ln_scale")[0], f("ln_eps")[0])
    xn = x / nrm * f("ln_g")[0]
    uv = xn @ f("uv_w").T + (f("uv_b") if "uv_b" in w else 0.0)
    uv = uv / (1.0 + np.exp(-uv)) if w["act"] == "SiLU" else np.maximum(uv, 0.0)
    e = (uv.shape[-1] - S) // 2
    u, v, base = uv[..., :e], uv[..., e:2 * e], uv[..., 2 * e:]
    q = base * f("gamma_q") + f("beta_q")
    k = base * f("gamma_k") + f("beta_k")
    ker = np.square(np.maximum(q @ np.swapaxes(k, -1, -2) / f("sqrt_s")[0], 0.0))
    out = (u * (ker @ v)) @ f("o_w").T + (f("o_b") if "o_b" in w else 0.0)
    xk = (x * f("res_scale") if "res_scale" in w else 0.0) + out    # (n, K, C)
    grid = f("priors")[np.asarray(anchor, np.int64)]                  # (n, 2)
    scale = (box[:, 2:] - box[:, :2]) * f("bbox_padding")[0]
    centre = (box[:, 2:] + box[:, :2]) * 0.5 - grid
    dim_t = f("dim_t")
    res = np.zeros((len(pose), K, 2))
    for a, (bk, fw, fb) in enumerate((("x_bins", "x_fc_w", "x_fc_b"), ("y_bins", "y_fc_w", "y_fc_b"))):
        bins = f(bk)[None] * scale[:, a:a + 1] + centre[:, a:a + 1]   # (n, J)
        fr = bins[..., None] / dim_t
        enc = np.concatenate((np.cos(fr), np.sin(fr)), -1) @ f(fw).T + f(fb)   # (n, J, C)
        hm = np.clip(xk @ np.swapaxes(enc, -1, -2), -f("hm_clamp")[0], f("hm_clamp")[0])   # (n, K, J)
        ex = np.exp(hm - hm.max(-1, keepdims=True))
        p = ex / (ex.sum(-1, keepdims=True) + f("softmax_eps")[0])
        res[..., a] = (p * bins[:, None]).sum(-1) + grid[:, a:a + 1]
    return res


class RtmoDccCpu(RtmoHead):
    """Stage D (docs/architecture/light-mainnet-design.md): the graph ends at the head's convs (tools/learned/export/export_head_size.py
    --dcc-cpu): scores, bboxes, kpt_scores and the pose vectors (1, n, P) (+ anchor_idx for a top-K graph). The same selection as
    rtmo_head, then the DCC (dcc_forward, weights from the graph's .dcc) for the kept rows only. The C++ (native/gate_net dcc_cpu.cpp,
    decode rtmo_dcc_cpu) is the live path; this is the reference and the ort backend's."""
    name = "rtmo_dcc_cpu"
    outputs = ("scores", "bboxes", "kpt_scores", "pose")

    def __init__(self, score_min, nms_iou, max_inst):
        super().__init__(score_min, nms_iou, max_inst)
        self.weights = None

    def load(self, model_path):
        self.weights = read_dcc(model_path + ".dcc")

    def check_shapes(self, shapes, input_wh):
        missing = [o for o in self.outputs if o not in shapes]
        if missing:
            raise NetConfigError("decoder %s: the graph has no output(s) %s (it has %s)" % (self.name, missing, sorted(shapes)))
        n = self.n_priors(input_wh)
        if "anchor_idx" in shapes:
            n = int(shapes["anchor_idx"][-1])
        p = int(shapes["pose"][-1])
        want = dict(scores=(1, n), bboxes=(1, n, 4), kpt_scores=(1, n, N_KPT), pose=(1, n, p))
        for k, v in want.items():
            if tuple(int(x) for x in shapes[k]) != v:
                raise NetConfigError("decoder %s: output %s is %s, expected %s" % (self.name, k, tuple(shapes[k]), v))
        if self.weights is not None and int(self.weights["p2k_w"].shape[1]) != p:
            raise NetConfigError("decoder %s: the DCC takes %d-d pose vectors, the graph gives %d" % (self.name, self.weights["p2k_w"].shape[1], p))

    def select(self, outs):
        """(kept row indices, n_raw): rtmo_head's selection"""
        sc = np.asarray(outs["scores"], np.float32).reshape(-1)
        m = sc > np.float32(self.score_min)
        idx = np.nonzero(m)[0]
        boxes = np.asarray(outs["bboxes"], np.float32).reshape(-1, 4)[idx]
        keep = nms(boxes.astype(np.float64), sc[idx].astype(np.float64), self.nms_iou)[: self.max_inst]
        return idx[keep], int(m.sum())

    def decode(self, outs, kpts_fn=None):
        """kpts_fn(pose, box, anchor) -> (n, 8, 2): another DCC (the C++, in the parity tool); default dcc_forward"""
        rows, n_raw = self.select(outs)
        sc = np.asarray(outs["scores"], np.float32).reshape(-1)[rows]
        bb = np.asarray(outs["bboxes"], np.float32).reshape(-1, 4)[rows]
        kc = np.asarray(outs["kpt_scores"], np.float32).reshape(-1, N_KPT)[rows]
        pv = np.asarray(outs["pose"], np.float32).reshape(len(np.asarray(outs["scores"]).reshape(-1)), -1)[rows]
        an = (np.rint(np.asarray(outs["anchor_idx"]).reshape(-1)[rows]).astype(np.int64) if "anchor_idx" in outs else rows)
        if len(rows) == 0:
            kp = np.zeros((0, N_KPT, 2))
        else:
            kp = (kpts_fn or (lambda p, b, a: dcc_forward(self.weights, p, b, a)))(pv, bb, an)
        return self._pack(sc, bb, kp, kc, n_raw)


DECODERS = {c.name: c for c in (RtmoHead, YoloHead, RtmoOrt, RtmoDccCpu)}


# ------------------------------------------------------------------ the model ----------
class NetConfig:
    """The DET_NET_* parameters, read once (live) when the learned mode is built; keyword
    overrides by key name (the tests, the tools)."""
    KEYS = ("DET_NET_ENGINE", "DET_NET_ENGINE_SHA256", "DET_NET_BACKEND", "DET_NET_DECODE", "DET_NET_INPUT_W",
            "DET_NET_INPUT_H", "DET_NET_SCORE_MIN", "DET_NET_NMS_IOU", "DET_NET_MAX_INST", "DET_NET_CORNER_CONF", "DET_NET_BORDER_PX",
            "DET_NET_FALLBACK", "DET_NET_LAT_P99_MS", "DET_NET_SELFTEST_N", "DET_NET_ORT_THREADS",
            "DET_NET_REQUIRE_GATE", "DET_NET_BEARING_MIN_SCORE", "DET_NET_TRUST_SIDE_FRAC", "DET_NET_GAP_FILL_V2",
            "DET_NET_AUX_POSE_PUBLISH", "DET_NET_AUX_REL_MAX", "DET_NET_AUX_POSE_MAX_RANGE_M", "DET_NET_AUX_POSE_MIN_RANGE_M",
            "DET_NET_AUX_POSE_SIGMA_FRAC", "DET_NET_AUX_ONBOARD", "DET_NET_AUX_HEAD", "DET_NET_AUX_BACKEND", "DET_NET_AUX_MODEL",
            "DET_NET_AUX_MODEL_SHA256", "DET_NET_AUX_HEAD_POSE", "DET_NET_AUX_HEAD_SIG_MAX", "DET_NET_AUX_HEAD_SIG_BIG",
            "DET_NET_AUX_HEAD_MAX_RANGE_M", "DET_NET_AUX_HEAD_MIN_SCORE",
            "DET_NET_AUX_HEAD_SIG_REL", "DET_NET_AUX_HEAD_FIRST", "DET_NET_AUX_PUBLISH_NORMAL",
            "DET_NET_AUX_HEAD_T", "DET_NET_AUX_HEAD_T_BANDS", "DET_NET_AUX_PER_GATE", "DET_NET_AUX_NEAR_OWNER")

    def __init__(self, **over):
        bad = sorted(set(over) - set(self.KEYS))
        if bad:
            raise NetConfigError("NetConfig: unknown key(s) %s" % bad)
        v = {k: params.get(k, live=True) for k in self.KEYS}
        v.update(over)
        self.engine = v["DET_NET_ENGINE"]
        self.sha256 = v["DET_NET_ENGINE_SHA256"]
        self.backend = v["DET_NET_BACKEND"]
        self.decode = v["DET_NET_DECODE"]
        self.input_wh = (int(v["DET_NET_INPUT_W"]), int(v["DET_NET_INPUT_H"]))
        self.score_min = float(v["DET_NET_SCORE_MIN"])
        self.nms_iou = float(v["DET_NET_NMS_IOU"])
        self.max_inst = int(v["DET_NET_MAX_INST"])
        self.corner_conf = float(v["DET_NET_CORNER_CONF"])
        self.border_px = float(v["DET_NET_BORDER_PX"])
        self.fallback = v["DET_NET_FALLBACK"]
        self.lat_p99_ms = float(v["DET_NET_LAT_P99_MS"])
        self.selftest_n = int(v["DET_NET_SELFTEST_N"])
        self.ort_threads = int(v["DET_NET_ORT_THREADS"])
        self.require_gate = bool(v["DET_NET_REQUIRE_GATE"])
        self.bearing_min_score = float(v["DET_NET_BEARING_MIN_SCORE"])
        self.trust_side_frac = float(v["DET_NET_TRUST_SIDE_FRAC"])
        self.gap_fill_v2 = bool(v["DET_NET_GAP_FILL_V2"])
        self.aux_pose_publish = bool(v["DET_NET_AUX_POSE_PUBLISH"])
        self.aux_rel_max = float(v["DET_NET_AUX_REL_MAX"])
        self.aux_pose_max_range_m = float(v["DET_NET_AUX_POSE_MAX_RANGE_M"])
        self.aux_pose_min_range_m = float(v["DET_NET_AUX_POSE_MIN_RANGE_M"])
        self.aux_pose_sigma_frac = float(v["DET_NET_AUX_POSE_SIGMA_FRAC"])
        self.aux_onboard = bool(v["DET_NET_AUX_ONBOARD"])
        self.aux_head = v["DET_NET_AUX_HEAD"]
        self.aux_backend = v["DET_NET_AUX_BACKEND"]
        self.aux_model = v["DET_NET_AUX_MODEL"]
        self.aux_model_sha256 = v["DET_NET_AUX_MODEL_SHA256"]
        self.aux_head_pose = bool(v["DET_NET_AUX_HEAD_POSE"])
        self.aux_head_sig_max = float(v["DET_NET_AUX_HEAD_SIG_MAX"])
        self.aux_head_sig_big = float(v["DET_NET_AUX_HEAD_SIG_BIG"])
        self.aux_head_max_range_m = float(v["DET_NET_AUX_HEAD_MAX_RANGE_M"])
        self.aux_head_min_score = float(v["DET_NET_AUX_HEAD_MIN_SCORE"])
        self.aux_head_sig_rel = float(v["DET_NET_AUX_HEAD_SIG_REL"])
        self.aux_head_first = bool(v["DET_NET_AUX_HEAD_FIRST"])
        self.aux_publish_normal = bool(v["DET_NET_AUX_PUBLISH_NORMAL"])
        self.aux_per_gate = bool(v["DET_NET_AUX_PER_GATE"])
        self.aux_near_owner = bool(v["DET_NET_AUX_NEAR_OWNER"])
        # the pose head's sigma temperature, single or per band of its predicted range (head_temperature.py): applied where the head runs
        # (amodal_server, gen_pose_head); read and checked here so a malformed spec fails at build, not mid-flight
        try:
            self.aux_head_t = _ht.check_single(v["DET_NET_AUX_HEAD_T"])
            self.aux_head_t_bands = _ht.parse_bands(v["DET_NET_AUX_HEAD_T_BANDS"])
        except _ht.TemperatureBandsError as e:
            raise NetConfigError("DET_NET_AUX_HEAD_T / _T_BANDS: %s" % e) from None

    def model_path(self):
        if not self.engine:
            raise NetConfigError("DET_NET_ENGINE is not set: --gate-detector learned needs a model "
                                 "(runs/archive/learned.yaml, or --param DET_NET_ENGINE=PATH)")
        p = os.path.expanduser(str(self.engine))
        if not os.path.isabs(p):
            p = os.path.join(REPO, p)
        if not os.path.isfile(p):
            raise NetConfigError("DET_NET_ENGINE %s: no such file" % p)
        return p


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sidecar(path):
    """<model>.json, written by scripts/build_net_engine.sh beside the engine (None: none)."""
    p = path + ".json"
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def check_sha(cfg, path):
    """The model's sha256, refused when DET_NET_ENGINE_SHA256 or the sidecar names another."""
    got = sha256_file(path)
    want = (cfg.sha256 or "").strip().lower()
    if want and want != got:
        raise NetConfigError("DET_NET_ENGINE %s hashes to %s, DET_NET_ENGINE_SHA256 says %s" % (path, got, want))
    sc = sidecar(path)
    if sc is not None and sc.get("sha256") and sc["sha256"] != got:
        raise NetConfigError("DET_NET_ENGINE %s hashes to %s, its sidecar %s.json says %s -- rebuilt or "
                             "copied without its sidecar" % (path, got, path, sc["sha256"]))
    return got


# The label pixel convention of the model's training labels, from its sidecar's `label_pixel_convention`.
# A model trained on the OLD labels ("corner-aligned-v1": the labels were scaled u / 3 from the 1920 frame while the
# training images were decimated by INTER_AREA, whose pixel i sits at (i + 0.5) / 3 - 0.5) answers CONTENT + 1/3
# CANVAS px in x and y at 640 wide: the 1920 -> 640 decimation scale s = 1/3 puts u at (u + 0.5) s - 0.5, the label
# was u s, the difference is 0.5 - 0.5 s = 1/3 px (tools/learned/tests/test_pixel_centre_convention.py, steps 1 and 6;
# on the pixel-centre branch, not in this tree). So the runtime SUBTRACTS it from every decoded keypoint, in canvas
# coordinates, before canvas_to_src; at the tap's 2/3 letterbox that is 0.5 tap px, 1.0 px at 1920. A "pixel-centre"
# model answers content and gets no shift. Bounding boxes get none either: they do not feed PnP.
LABEL_SHIFT_CANVAS_PX = MappingProxyType({"corner-aligned-v1": 0.5 - 0.5 * (1.0 / 3.0), "pixel-centre": 0.0})


def label_shift_canvas(path):
    """The canvas-pixel shift to subtract from this model's decoded keypoints (x and y): its sidecar's
    label_pixel_convention. Refused (a missing sidecar, a missing field, an unknown name) when it is not known."""
    sc = sidecar(path)
    where = "%s.json" % path
    if sc is None:
        raise NetConfigError("%s: no sidecar, so no label_pixel_convention (one of %s) -- the runtime must know "
                             "which pixel convention the model's labels used" % (where, sorted(LABEL_SHIFT_CANVAS_PX)))
    conv = sc.get("label_pixel_convention")
    if conv not in LABEL_SHIFT_CANVAS_PX:
        raise NetConfigError("%s: label_pixel_convention %r is %s; one of %s"
                             % (where, conv, "missing" if conv is None else "unknown", sorted(LABEL_SHIFT_CANVAS_PX)))
    return conv, LABEL_SHIFT_CANVAS_PX[conv]


class NetFrame:
    """One tap frame's instances in TAP pixels, highest score first, and the stage times (ms)."""
    __slots__ = ("scores", "bboxes", "kpts", "kpt_scores", "n_raw", "ms")

    def __init__(self, scores, bboxes, kpts, kpt_scores, n_raw, ms):
        self.scores, self.bboxes, self.kpts, self.kpt_scores = scores, bboxes, kpts, kpt_scores
        self.n_raw, self.ms = int(n_raw), ms

    def __len__(self):
        return len(self.scores)


class CornerNet(ABC):
    """tap BGR -> NetFrame. Built from a NetConfig; every refusal is in the constructor."""
    name = None

    def __init__(self, cfg):
        self.cfg = cfg
        if cfg.decode not in DECODERS:
            raise NetConfigError("DET_NET_DECODE %r: one of %s" % (cfg.decode, sorted(DECODERS)))
        self.decoder = DECODERS[cfg.decode](cfg.score_min, cfg.nms_iou, cfg.max_inst)
        if self.name not in self.decoder.backends:
            raise NetConfigError("DET_NET_DECODE %s cannot run on DET_NET_BACKEND %s (only %s)"
                                 % (cfg.decode, self.name, "/".join(self.decoder.backends)))
        self.path = cfg.model_path()
        self.sha256 = check_sha(cfg, self.path)
        if hasattr(self.decoder, "load") and self.name == "ort":
            self.decoder.load(self.path)          # rtmo_dcc_cpu on the ort backend: the graph's .dcc (the trt backend's C++ loads its own)
        self.label_convention, self.shift_canvas = label_shift_canvas(self.path)

    @abstractmethod
    def infer(self, tap_bgr):
        """One frame -> NetFrame (tap pixels)."""

    @abstractmethod
    def describe(self):
        """dict: what was built (PREFLIGHT prints it)."""


class OrtCornerNet(CornerNet):
    """onnxruntime on the CPU, letterbox and decode in numpy: the reference."""
    name = "ort"

    def __init__(self, cfg):
        super().__init__(cfg)
        if not self.path.endswith(".onnx"):
            raise NetConfigError("DET_NET_BACKEND ort runs an .onnx graph, not %s" % self.path)
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise NetConfigError("DET_NET_BACKEND ort: onnxruntime is not importable (%s)" % e)
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, cfg.ort_threads)
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(self.path, sess_options=so, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()
        if len(inp) != 1:
            raise NetConfigError("%s: %d inputs, the runtime feeds one" % (self.path, len(inp)))
        self.inp = inp[0].name
        w, h = cfg.input_wh
        if tuple(inp[0].shape) != (1, 3, h, w):
            raise NetConfigError("%s: input %s is %s, DET_NET_INPUT_W/H say (1, 3, %d, %d)"
                                 % (self.path, self.inp, tuple(inp[0].shape), h, w))
        self.outs = [o.name for o in self.sess.get_outputs()]
        # a dynamic dimension (the ORT flavour's row count) reads as 1 for the shape test
        shapes = {o.name: tuple(x if isinstance(x, int) else 1 for x in o.shape) for o in self.sess.get_outputs()}
        self.decoder.check_shapes(shapes, cfg.input_wh)
        self.version = "onnxruntime %s" % ort.__version__

    def infer(self, tap_bgr):
        t0 = time.perf_counter()
        h0, w0 = tap_bgr.shape[:2]
        w, h = self.cfg.input_wh
        s, px, py = letterbox_affine(w0, h0, w, h)
        can = letterbox(tap_bgr, w, h)
        x = np.ascontiguousarray(can.transpose(2, 0, 1)[None].astype(np.float32))
        t1 = time.perf_counter()
        out = dict(zip(self.outs, self.sess.run(None, {self.inp: x})))
        t2 = time.perf_counter()
        d = self.decoder.decode(out)
        bb = canvas_to_src(d["bboxes"].reshape(-1, 2, 2), s, px, py).reshape(-1, 4)    # boxes: no shift
        kp = canvas_to_src(np.asarray(d["kpts"], np.float64) - self.shift_canvas, s, px, py)
        t3 = time.perf_counter()
        return NetFrame(d["scores"], bb, kp, d["kpt_scores"], d["n_raw"],
                        dict(pre=(t1 - t0) * 1e3, infer=(t2 - t1) * 1e3, decode=(t3 - t2) * 1e3,
                             total=(t3 - t0) * 1e3))

    def describe(self):
        return dict(backend=self.name, model=self.path, sha256=self.sha256, decode=self.decoder.name,
                    input_wh=list(self.cfg.input_wh), runtime=self.version,
                    label_pixel_convention=self.label_convention)


class TrtCornerNet(CornerNet):
    """TensorRT through _gate_net_native.LearnedFrameDriver (native/gate_net): letterbox, enqueueV3
    on its own CUDA stream, the same decode in C++."""
    name = "trt"

    def __init__(self, cfg):
        super().__init__(cfg)
        if not self.path.endswith((".engine", ".plan")):
            raise NetConfigError("DET_NET_BACKEND trt runs a TensorRT .engine, not %s" % self.path)
        try:
            import _gate_net_native as gnn
        except ImportError as e:
            raise NetConfigError("DET_NET_BACKEND trt: _gate_net_native is not built (%s) -- "
                                 "native/build.sh gate_net, on a machine with TensorRT" % e)
        self.version = "TensorRT %s" % gnn.trt_version()
        sc = sidecar(self.path)
        if sc is not None and sc.get("trt_version") and sc["trt_version"] != gnn.trt_version():
            raise NetConfigError("engine %s was built by TensorRT %s, this runtime is %s -- rebuild it here "
                                 "(scripts/build_net_engine.sh)" % (self.path, sc["trt_version"], gnn.trt_version()))
        w, h = cfg.input_wh
        try:
            self.drv = gnn.LearnedFrameDriver(dict(engine=self.path, decode=cfg.decode, input_w=w, input_h=h,
                                                   score_min=cfg.score_min, nms_iou=cfg.nms_iou,
                                                   max_inst=cfg.max_inst, n_priors=self.decoder.n_priors((w, h))))
        except (RuntimeError, ValueError) as e:
            raise NetConfigError("engine %s: %s" % (self.path, e))

    def infer(self, tap_bgr):
        sc, bb, kp, kc, n_raw, ms = self.drv.infer(np.ascontiguousarray(tap_bgr))
        # the C++ driver returns tap pixels (canvas_to_src is done there): the label shift, in canvas pixels before
        # the map, is shift / s in tap pixels after it -- the same corrected corners the ORT path gives
        s = letterbox_affine(tap_bgr.shape[1], tap_bgr.shape[0], *self.cfg.input_wh)[0]
        kp = np.asarray(kp, np.float64).reshape(-1, N_KPT, 2) - self.shift_canvas / s
        return NetFrame(np.asarray(sc, np.float64), np.asarray(bb, np.float64).reshape(-1, 4),
                        kp,
                        np.asarray(kc, np.float64).reshape(-1, N_KPT), n_raw, dict(ms))

    def describe(self):
        return dict(backend=self.name, model=self.path, sha256=self.sha256, decode=self.decoder.name,
                    input_wh=list(self.cfg.input_wh), runtime=self.version, engine=self.drv.info(),
                    label_pixel_convention=self.label_convention)


BACKENDS = {c.name: c for c in (OrtCornerNet, TrtCornerNet)}


def build_net(cfg=None):
    """The CornerNet DET_NET_BACKEND names, or NetConfigError."""
    cfg = cfg or NetConfig()
    if cfg.backend not in BACKENDS:
        raise NetConfigError("DET_NET_BACKEND %r: one of %s" % (cfg.backend, sorted(BACKENDS)))
    return BACKENDS[cfg.backend](cfg)


# ------------------------------------------------------------------ corners -> GateCorners --
def _quad_area(q):
    q = np.asarray(q, np.float64)
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _mean_side(q):
    return float(np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]))


def _absent_corners_outside(uv8, pres, img_w, img_h, margin):
    """{side: bool}: does an ABSENT corner lie past that border? (tools/learned/eval/pose_stage.py,
    where it was measured: a gate cut by the frame never touches the border in a net's box, so the
    verdict's no_hole branch refused it; the homography of the gate square through the >= 4 present
    corners projects the absent ones.) Fewer than 4 present, all 8, or a degenerate fit: none."""
    out = dict(left=False, top=False, right=False, bottom=False)
    if pres.all() or pres.sum() < 4:
        return out
    import cv2
    import gate_corners_v2 as gc2
    k = gc2._CONCENTRIC_K
    obj = np.array([(-k, k), (k, k), (k, -k), (-k, -k), (-1, 1), (1, 1), (1, -1), (-1, -1)], np.float64)
    H, _ = cv2.findHomography(obj[pres], np.asarray(uv8, np.float64)[pres], 0)
    if H is None or not np.all(np.isfinite(H)):
        return out
    q = cv2.perspectiveTransform(obj[~pres].reshape(-1, 1, 2), H).reshape(-1, 2)
    if not np.all(np.isfinite(q)):
        return out
    out["left"] = bool((q[:, 0] < -margin).any())
    out["right"] = bool((q[:, 0] > img_w - 1 + margin).any())
    out["top"] = bool((q[:, 1] < -margin).any())
    out["bottom"] = bool((q[:, 1] > img_h - 1 + margin).any())
    return out


def cand_for(uv8, box, cid, score, img_w, img_h, margin=2.0):
    """The GateCandidate a net instance carries: its own geometry (pose_stage.cand_for, the same
    numbers; test_gate_net holds the two equal). bbox and touches from the present corners and the
    net's box, outer/hole points the quads, area the ring's (the verdict's ring_fill is 1 by
    construction), est_outer_side the outer quad's mean side (else the inner's / concentric_k), no mask."""
    import gate_corners_v2 as gc2
    import gate_segment_v2 as gs2
    k = gc2._CONCENTRIC_K
    pres = np.all(np.isfinite(uv8), axis=1)
    outer = uv8[4:8] if pres[4:8].all() else None
    inner = uv8[0:4] if pres[0:4].all() else None
    pts = uv8[pres]
    xs = list(pts[:, 0]) + [box[0], box[2]]
    ys = list(pts[:, 1]) + [box[1], box[3]]
    x0 = int(max(0, math.floor(min(xs))))
    y0 = int(max(0, math.floor(min(ys))))
    x1 = int(min(img_w, math.ceil(max(xs)) + 1))
    y1 = int(min(img_h, math.ceil(max(ys)) + 1))
    touches = dict(left=x0 <= margin, top=y0 <= margin, right=x1 - 1 >= img_w - 1 - margin,
                   bottom=y1 - 1 >= img_h - 1 - margin)
    for side, hit in _absent_corners_outside(uv8, pres, img_w, img_h, margin).items():
        touches[side] = touches[side] or hit
    if outer is not None:
        side = _mean_side(outer)
    elif inner is not None:
        side = _mean_side(inner) / k
    else:
        side = float(max(x1 - x0, y1 - y0))
    ao = _quad_area(outer) if outer is not None else (_quad_area(inner) / k ** 2 if inner is not None
                                                      else float((x1 - x0) * (y1 - y0)))
    ai = _quad_area(inner) if inner is not None else ao * k ** 2
    opts = (outer if outer is not None else pts).astype(np.float32).reshape(-1, 2)
    return gs2.GateCandidate(
        cid=int(cid), outer_pts=opts, outer_all_pts=opts.copy(),
        hole_pts=None if inner is None else inner.astype(np.float32).reshape(-1, 2),
        bbox=(x0, y0, x1, y1), area_px=float(max(ao - ai, 0.0)), hole_area_px=float(ai if inner is not None else 0.0),
        touches=touches, clipped=bool(any(touches.values())), opening_ok=None, est_outer_side_px=float(side),
        split_from=None, merged_junk=False, mask=None, trace=["net score %.4f" % score], nested_in=None,
        stacked_half=False)


def corner_slots(kp, kc, img_w, img_h, corner_conf, border_px=0.0):
    """(uv8 float32 NaN-absent, vis8, src8) of one instance: present = kpt_score >= corner_conf,
    finite and inside the image, at least border_px (DET_NET_BORDER_PX) from its border; present corners
    are vis 2 with src 'net'."""
    b = float(border_px)
    ok = (np.asarray(kc) >= corner_conf) & np.all(np.isfinite(kp), axis=1)
    ok &= (kp[:, 0] >= b) & (kp[:, 0] <= img_w - 1 - b) & (kp[:, 1] >= b) & (kp[:, 1] <= img_h - 1 - b)
    uv8 = np.where(ok[:, None], kp, np.nan).astype(np.float32)
    return uv8, np.where(ok, 2, 0).astype(int), ["net" if o else "none" for o in ok]


def gate_corners(nf, img, K, dist, corner_conf, upright=None, border_px=0.0):
    """NetFrame -> [GateCorners] through v2's own step 4 (NativeV2.pose_stage, the C++ the flown v2
    poses come from)."""
    import gate_corners_v2 as gc2
    import gate_v2_native as v2n
    h, w = img.shape[:2]
    core = v2n._core_for(img, K=K, dist=dist)
    out = []
    for i in range(len(nf)):
        uv8, vis8, src8 = corner_slots(nf.kpts[i], nf.kpt_scores[i], w, h, corner_conf, border_px)
        cand = cand_for(uv8.astype(np.float64), nf.bboxes[i], -(i + 1), float(nf.scores[i]), w, h)
        g0 = gc2.GateCorners(uv8=uv8, vis8=vis8, src8=src8, pose=None, pose_trusted=False, demoted=[],
                             reasons=[], cand=cand)
        g0.centre_uv = None
        # upright (--gate-upright level): the trust test levelled with the frame's attitude; None = flown
        g = v2n._gc(core.pose_stage(g0, False, -1, "smc") if upright is None
                    else core.pose_stage(g0, False, -1, "smc", upright.as_tuple()))
        g.cand = cand
        g.conf8 = np.where(np.isfinite(uv8).all(axis=1), np.asarray(nf.kpt_scores[i], np.float64), np.nan)   # pose_uncertainty
        g.reasons = ["net: score %.4f, %d corner(s) >= %.2f"
                     % (nf.scores[i], int((vis8 > 0).sum()), corner_conf)] + list(g.reasons)
        out.append(g)
    return out


# ------------------------------------------------------------------ the fallback ----------
class Fallback(ABC):
    """Whether the classical V1pV2 runs on this frame instead of the net's sightings. `merge` True: the
    classical cascade runs on every frame and the net's sightings are merged into it per blob (needed()
    is then never asked)."""
    name = None
    merge = False
    combine = None      # merge True: fn(gd, det, first, net_obs, frame_all, img, upright) -> the frame's list

    @abstractmethod
    def needed(self, n_inst, net_published):
        """n_inst: the net's instances after decode; net_published: its sightings past the publish gate."""


class FallbackOff(Fallback):
    name = "off"

    def needed(self, n_inst, net_published):
        return False


class FallbackNoInstances(Fallback):
    name = "no_instances"

    def needed(self, n_inst, net_published):
        return n_inst == 0


class FallbackNoPublish(Fallback):
    name = "no_publish"

    def needed(self, n_inst, net_published):
        return len(net_published) == 0


class FallbackMerge(Fallback):
    """The classical cascade on EVERY frame, the net's published sightings merged into it per blob by
    the rule V1pV2 merges v2's (merge_net_into): every classical row out unchanged, a net row added
    where no classical row is the same blob, or where it is ranged and the classical rows on that
    blob are not. The learned mode's ranged near field: the classical hsv+partial / nf-* fits (the
    net's own near-field fits are 4.6-12 px off at 2-3 m, over v2's 4 px trust bar; 0185, gate 9)."""
    name = "merge"
    merge = True

    def needed(self, n_inst, net_published):
        return False

    @staticmethod
    def combine(*a, **k):
        return merge_net_into(*a, **k)


class FallbackGap(Fallback):
    """The classical cascade on EVERY frame, but the NET wins (gap_net_into): every net sighting goes out,
    and a classical row is added only on a blob where the net has no RANGED sighting this frame (IoU >
    DET_MERGE_IOU with one). `merge` lets a ranged classical row displace the net's copy of a blob; on the
    blurred and re-lit 0185 honest-set variants the net alone out-ranges both classical detectors, and
    `merge` gave most of that back (2026-10-18). `gap` keeps the net's rows and fills only its gaps -- the
    near field 0185 diverged without."""
    name = "gap"
    merge = True

    def needed(self, n_inst, net_published):
        return False

    @staticmethod
    def combine(*a, **k):
        return gap_net_into(*a, **k)


FALLBACKS = {c.name: c for c in (FallbackOff, FallbackNoInstances, FallbackNoPublish, FallbackMerge, FallbackGap)}


# ------------------------------------------------------------------ the learned publish rules --
def instance_score(o):
    """The net instance score of a sighting the net made (its candidate's trace 'net score %.4f',
    cand_for); NaN for anything else."""
    g = getattr(o, "_v2_gc", None)
    cand = getattr(g, "cand", None) if g is not None else None
    for t in (getattr(cand, "trace", None) or ()):
        if isinstance(t, str) and t.startswith("net score "):
            return float(t[len("net score "):])
    return float("nan")


def net_publish_rule(obs, require_gate=False, bearing_min_score=0.0):
    """The learned mode's own rule on its published rows (after v2's chain): `require_gate` withholds a
    sighting whose verdict is not 'gate' (the verdict 'uncertain' rows v2's chain publishes
    bearing-only: on 0185 a red scissor lift at score 0.33-0.49 fused as gate 8 at 34 m);
    `bearing_min_score` withholds a BEARING-ONLY sighting whose instance score is under it. Ranged
    sightings are never touched by the score bar. Both off: the list as it came."""
    if not require_gate and bearing_min_score <= 0.0:
        return obs
    out = []
    for o in obs:
        if require_gate and getattr(o, "verdict", None) != "gate":
            continue
        if (bearing_min_score > 0.0 and not getattr(o, "range_trusted", False)
                and not instance_score(o) >= bearing_min_score):
            continue
        out.append(o)
    return out


def retrust_by_side(gcs, frac, upright=None):
    """DET_NET_TRUST_SIDE_FRAC: v2's step-4 trust test on the net's GateCorners with the reprojection
    bar max(trusted_reproj_px, frac x the outer side) in place of the fixed trusted_reproj_px (4 px on a
    MAX residual). Only a pose the fixed bar refused is re-tested, and only that bar changes: n_pts >= 4,
    the concentric-independence count (its refusal line in `reasons` keeps the pose untrusted) and the
    normal tilt are the step's own. The side is the localize filter's (_side_px: the outer square's
    longest edge, else the inner's scaled to the outer; NaN -> the fixed bar). The localize filter's bar
    is max(k sigma, DET_V2_FILTER_REPROJ_ALPHA x side) = 2.5 % of the side, above any frac used here, so
    it is unchanged. Returns how many poses it trusted."""
    if frac <= 0.0:
        return 0
    import gate_upright as _gu
    import gate_localize_filter_v2 as glf
    import gate_v2_native as v2n
    ccfg = v2n._defaults()[1]
    n = 0
    for g in gcs:
        pose = getattr(g, "pose", None)
        if pose is None or g.pose_trusted:
            continue
        if any("independent of the concentric model" in r for r in g.reasons):
            continue
        side = glf._side_px(g)
        bar = max(ccfg.trusted_reproj_px, frac * side) if np.isfinite(side) else ccfg.trusted_reproj_px
        tilt = _gu.tilt_cv(pose.normal_cam, upright)
        if pose.reproj_max_px <= bar and pose.n_pts >= 4 and tilt <= ccfg.max_normal_tilt_z:
            g.pose_trusted = True
            g.reasons.append("net: pose TRUSTED by DET_NET_TRUST_SIDE_FRAC %.4f: reproj %.2f px <= bar %.2f "
                             "(side %.0f px)" % (frac, pose.reproj_max_px, bar, side))
            n += 1
    return n


def merge_net_into(gd, det, first, net_obs, frame_all, img, upright=None):
    """FallbackMerge's frame: gate_detector._observe_all_v1pv2 with the net's published sightings in
    the place of v2's (`_merge_v2_into`'s per-blob rule, its stacked-pair demotion and loose-fit yield
    first; the far bound, union dedup and the near-field pad rule after). gate_detector is not changed:
    V1pV2 itself does not run through here."""
    if first:
        first = det._stacked_pair_demote(frame_all, first)
        if gd.V3_LOOSE_FIT_YIELDS:
            first = gd._loose_fit_yield(net_obs, first)
        add = []
        for o in net_obs:
            iou_same = gd.V3_CHROMA_SAME_BLOB_IOU if gd._v3_chroma(o) else gd.MERGE_IOU
            same = [p for p in first if gd._bbox_iou(o.bbox_used, p.bbox_used) > iou_same]
            if not same:
                add.append(o)
            elif o.range_trusted and not any(p.range_trusted for p in same):
                add.append(o)
        merged = list(first) + add
        merged.sort(key=lambda o: o.area_px if o.area_px is not None else 0.0, reverse=True)
    else:
        merged = list(net_obs)
    out = gd.union_dedup(det._far_bound(merged))
    if gd.DET_V3_NF_PAD_SUPPRESS:
        drop = set(gd.nf_pad_withheld(out, img.shape[0]))
        if drop:
            gd.VIS_OBSERVE_STATS['nf_pad_withheld'] = gd.VIS_OBSERVE_STATS.get('nf_pad_withheld', 0) + len(drop)
            out = [o for i, o in enumerate(out) if i not in drop]
    return out


def gap_v2_fill(gd, net_obs, v2_rows, first=()):
    """DET_NET_GAP_FILL_V2's rows: each RANGED v2 row (V1pV2's v2 arm) whose box overlaps, by more than
    DET_MERGE_IOU, a published net sighting that is NOT range-trusted, and overlaps no ranged net sighting
    and no ranged classical row (V1pV2's own rule: v2 joins only a blob v1 could not range). Nothing else of
    v2's goes out: on a blob the net never saw, or saw and ranged, the gap fill is the classical rows as before."""
    def boxes(rows, ranged):
        return [o.bbox_used for o in rows if bool(getattr(o, "range_trusted", False)) == ranged and o.bbox_used is not None]
    unranged, ranged = boxes(net_obs, False), boxes(net_obs, True) + boxes(first or [], True)
    return [o for o in (v2_rows or []) if getattr(o, "range_trusted", False) and o.bbox_used is not None
            and any(gd._bbox_iou(o.bbox_used, b) > gd.MERGE_IOU for b in unranged)
            and not any(gd._bbox_iou(o.bbox_used, b) > gd.MERGE_IOU for b in ranged)]


def gap_net_into(gd, det, first, net_obs, frame_all, img, upright=None, v2_fill=None):
    """FallbackGap's frame: every net sighting, plus each classical row whose box overlaps no RANGED net
    sighting by more than DET_MERGE_IOU (the per-blob test V1pV2's merge uses; the detector has no map
    identity to match by). A net bearing on a blob does not block the classical row there: the gap is
    "no ranged net sighting". Then the far bound, union dedup and the near-field pad rule, as merge."""
    ranged = [o.bbox_used for o in net_obs if getattr(o, "range_trusted", False) and o.bbox_used is not None]
    add = [c for c in (first or [])
           if c.bbox_used is None or not any(gd._bbox_iou(c.bbox_used, b) > gd.MERGE_IOU for b in ranged)]
    merged = list(net_obs) + add + (gap_v2_fill(gd, net_obs, v2_fill, first) if v2_fill else [])
    merged.sort(key=lambda o: o.area_px if o.area_px is not None else 0.0, reverse=True)
    out = gd.union_dedup(det._far_bound(merged))
    if gd.DET_V3_NF_PAD_SUPPRESS:
        drop = set(gd.nf_pad_withheld(out, img.shape[0]))
        if drop:
            gd.VIS_OBSERVE_STATS['nf_pad_withheld'] = gd.VIS_OBSERVE_STATS.get('nf_pad_withheld', 0) + len(drop)
            out = [o for i, o in enumerate(out) if i not in drop]
    return out


# ------------------------------------------------------------------ the amodal fallback (offline) --
# An OFFLINE hook, None on the board: a callable returning this frame's amodal-net detections (the
# gate-relative-pose-net fallback, tools/sim_racing/amodal_fallback_frames.py), set by
# tools/replay/v1pv2_frames.py --aux-npz. Each is a dict(uv8 (8, 2) tap px in v2's slot order,
# flag (8,) 0 out / 1 hidden / 2 seen / 3 behind, score, range_m, accepted, idx). LearnedStage.observe
# offers ONE of them -- the largest that its own rule accepts, within AUX_MAX_RANGE_M and at
# AUX_MIN_SCORE -- only on a frame whose published list has no ranged sighting, through the SAME chain
# as the net's (pose_stage, verdict, localize filter, DET_VERIFIED_ONLY, cap, far bound) on a
# publisher of its own. Its sightings are tagged AUX_METHOD and carry `_aux_idx` and `_aux_pub` (what was published: src
# "pose_head" / "corner_pnp" / "corner_v2chain", idx, and for the two pose paths t, R, cov_t, cov_n_deg, rel_sigma in the OpenCV
# camera frame; the logs' pub_* fields, tools/sim_racing/amodal_online.py and v1pv2_frames' aux_published.npz).
AUX_SOURCE = None
AUX_MAX_RANGE_M = 3.0
AUX_MIN_SCORE = 0.5
AUX_METHOD = "v2+amodal+"

# DET_NET_AUX_POSE_PUBLISH (params.yaml, default on since 2026-10-23 with run11; only reached when AUX_SOURCE is set, i.e. offline or in the sim harness): the
# amodal detection's OWN 8-corner PnP pose is published as a range-trusted sighting, instead of its 2-3 seen in-frame
# corners going through v2's pose stage, verdict and localize filter (which by construction refuse a gate that is mostly
# out of the picture: 0 ranged fallback fixes in 41 sim flights, tools/sim_racing/fallback_section_audit.py). Its gates:
# score >= AUX_MIN_SCORE, the pose's relative sigma sqrt(trace(cov_t)/3)/|t| <= DET_NET_AUX_REL_MAX, |t| <= DET_NET_AUX_POSE_MAX_RANGE_M
# (and >= DET_NET_AUX_POSE_MIN_RANGE_M, default 0: run7 reads gates at 1.8-3.5 m 0.3-0.7 m too far, measured 2026-10-23),
# a normal that passes the detector's horizontality guard. Its noise is the PnP's own covariance (cov_t, cov_n_deg) as
# `external_pose_cov` (pose_uncertainty passes it through under --gate-map-pose-cov) and its along-ray sigma as
# range_sigma_m (the fixed model). map_fusion's association is the last guard. A detection needs t, R, cov_t, cov_n_deg
# (amodal_server / amodal_fallback_frames give them); one without is never published this way. A frame where nothing
# passes falls through to the chain above, unchanged.
# DET_NET_AUX_ONBOARD (params.yaml, default OFF; learned mode only): the same fallback ON THE BOARD, in this process. The
# LearnedStage builds flight_client/aux_heads.AuxSource (DET_NET_AUX_HEAD's graph on DET_NET_AUX_BACKEND: a TensorRT engine
# through _gate_net_native.TrtEngine, or onnxruntime) at construction (every refusal there, as for the main net) and calls it
# with THIS frame's tap where AUX_SOURCE would be called; it takes precedence over AUX_SOURCE. Its rows are amodal_server's.
AUX_POSE_METHOD = "v2+amodal+pnp+own"       # 'v2' prefix: map_fusion's v2 rules; '+pnp': its length is a PnP range
AUX_GATE_INNER_M, AUX_GATE_OUTER_M = 1.4986, 2.69875     # tools/amodal_corners/pose.py's model (the PnP it was solved with)


def _quad_area_outer(uv8):
    q = np.asarray(uv8, float)[4:8]
    return 0.5 * abs(float(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1))))


def aux_pose_pick(dets, rel_max=0.12, max_range_m=6.0, min_score=None, min_range_m=0.0):
    """The one amodal detection whose own pose a frame may publish (DET_NET_AUX_POSE_PUBLISH): a pose (t, R, cov_t),
    score >= min_score, rel_sigma <= rel_max, min_range_m <= |t| <= max_range_m, in front of the camera; the largest outer
    square of those."""
    min_score = AUX_MIN_SCORE if min_score is None else min_score
    best, best_a = None, -1.0
    for d in dets:
        t, R, cov = d.get("t"), d.get("R"), d.get("cov_t")
        if t is None or R is None or cov is None:
            continue
        t = np.asarray(t, float).reshape(-1)
        if t.shape != (3,) or not np.all(np.isfinite(t)) or t[2] <= 0.0 or not np.all(np.isfinite(np.asarray(R, float))):
            continue
        rel = d.get("rel_sigma")
        if rel is None or not math.isfinite(float(rel)) or float(rel) > rel_max:
            continue
        if not (float(d["score"]) >= min_score and min_range_m <= float(np.linalg.norm(t)) <= max_range_m):
            continue
        a = _quad_area_outer(np.nan_to_num(np.asarray(d["uv8"], float)))
        if a > best_a:
            best, best_a = d, a
    return best


AUX_HEAD_METHOD = "v2+amodal+pnp+head"   # the direct pose head's pose ('+pnp': map_fusion treats its length as a measured range)


def aux_head_pick(dets, sig_max=0.15, sig_big=1.0, max_range_m=6.0, min_score=None, sig_rel=0.0):
    """DET_NET_AUX_HEAD_POSE: the one amodal detection whose DIRECT pose-head pose (head_t, head_R, head_cov_t, head_cov_n_deg, head_sig =
    its three position sigmas along the gate's axes) a frame may publish: score >= min_score, |t| <= max_range_m, the middle sigma <= sig_max
    (or <= sig_rel x |t| when that is larger: DET_NET_AUX_HEAD_SIG_REL, a range-proportional bar for the 3-6 m approach)
    and the largest <= sig_big; the smallest middle sigma of those.  Returns a dict in aux_pose_observation's shape (t, R, cov_t, cov_n_deg,
    rel_sigma, ...) with method AUX_HEAD_METHOD, or None."""
    min_score = AUX_MIN_SCORE if min_score is None else min_score
    best, best_s = None, float("inf")
    for d in dets:
        t, R, cov, sg = d.get("head_t"), d.get("head_R"), d.get("head_cov_t"), d.get("head_sig")
        if t is None or R is None or cov is None or sg is None:
            continue
        t = np.asarray(t, float).reshape(-1)
        sg = np.sort(np.asarray(sg, float).reshape(-1))
        if t.shape != (3,) or sg.shape != (3,) or not (np.all(np.isfinite(t)) and np.all(np.isfinite(sg))):
            continue
        r = float(np.linalg.norm(t))
        if not (float(d["score"]) >= min_score and r <= max_range_m and sg[1] <= max(sig_max, sig_rel * r) and sg[2] <= sig_big):
            continue
        if sg[1] < best_s:
            best, best_s = d, float(sg[1])
    if best is None:
        return None
    t = np.asarray(best["head_t"], float).reshape(3)
    cov = np.asarray(best["head_cov_t"], float).reshape(3, 3)
    out = dict(best, t=t.tolist(), R=best["head_R"], cov_t=cov.tolist(), cov_n_deg=best.get("head_cov_n_deg"),
               rel_sigma=float(np.sqrt(max(np.trace(cov), 0.0) / 3.0)) / max(float(np.linalg.norm(t)), 1e-6), method=AUX_HEAD_METHOD)
    return out


# DET_NET_AUX_PER_GATE (params.yaml, default off): the fallback per GATE instead of per frame. Off (as flown), the fallback is
# asked only on a frame with no range-trusted sighting at all, so a far gate the main net ranges takes the fallback away from
# the near, clipped gate the net cannot range (gsc-realgap: 0200 lost 10 near amodal fixes at 2.3-2.7 m, 0111 22 at 5.2-6.0 m,
# when far gates were freed). On, a frame with ranged sightings asks it too, and a detection is offered unless it is the SAME
# gate as one of them: a pose centre of its own (head_t or t; either one close is enough) within AUX_SAME_GATE_M of the
# ranged sighting's centre. What the per-frame rule protected is kept per gate: no second, worse fix of a gate the frame
# already ranged, and nothing the same-gate test cannot place -- the fallback's sightings are tested again as published, and
# only a range-trusted one of another gate joins (a bearing-only one has no centre to tell it apart).
AUX_SAME_GATE_M = AUX_GATE_OUTER_M / 2.0    # 1.349 m: distinct rings' centres are >= one outer width apart (9t/9b touch: 2.699 m)


AUX_FREED_REASON = "ext_bg_behind"        # verdict_v2.cpp kEXT_BG_BEHIND

# DET_NET_AUX_NEAR_OWNER (params.yaml, default off; gap185, step3/progress.md 2026-11-05): the fallback OWNS the gates nearer than
# anything the main net ranges. As DET_NET_AUX_PER_GATE a frame with ranged sightings asks the fallback too and a detection of a
# ranged gate is not offered; in addition a detection is offered only if its own pose centre is NEARER than the frame's nearest
# ranged sighting. The near, frame-cut gate the net cannot range is the fallback's (GSC's) case; a gate farther than one the main
# net ranges is in the main net's domain, where its refusal is information and the fallback's partial rows are weakest (judge set:
# every extra wrong row of the plain per-gate rule was a 13-20 m partial). The per-frame rule's flaw this removes: a far ranged
# gate took the near gate's fallback away for 0.3-1.2 s at a time (0200 g6/g1, 0135 g6/g4).


def aux_same_gate(pos_body, taken, d_m=None):
    """True when the body-frame point pos_body is within d_m (AUX_SAME_GATE_M) of the centre of any sighting in `taken`."""
    d_m = AUX_SAME_GATE_M if d_m is None else d_m
    p = np.asarray(pos_body, float).reshape(-1)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        return False
    for o in taken:
        q = getattr(o, "pos_body_xyz", None)
        if q is None:
            continue
        q = np.asarray(q, float).reshape(-1)
        if q.shape == (3,) and np.all(np.isfinite(q)) and float(np.linalg.norm(p - q)) < d_m:
            return True
    return False


def aux_asked(cfg, obs):
    """Whether the frame asks the amodal fallback, and the ranged sightings it must not duplicate: (True, None) on a frame
    with no range-trusted sighting (as flown); (True, those sightings) on any other under DET_NET_AUX_PER_GATE; else (False, None)."""
    taken = [o for o in obs if getattr(o, "range_trusted", False)]
    if not taken:
        return True, None
    if getattr(cfg, "aux_per_gate", False) or getattr(cfg, "aux_near_owner", False):
        return True, taken
    # det-fargate (DET_V3_EXT_BG_BEHIND): a sighting the verdict freed from printed_on_red (its first reason "ext_bg_behind": a
    # gate standing in front of other gates) does not take the frame's fallback away -- the near gate's fallback is not the
    # freed gate's business. Only the freed gate's own detections are withheld (aux_free against it). With no freed sighting
    # (the flag off) this is the flown per-frame rule exactly.
    if all(getattr(o, "verdict_reason", None) == AUX_FREED_REASON for o in taken):
        return True, taken
    return False, None


def aux_free(gd, dets, taken, d_m=None, near_owner=False):
    """DET_NET_AUX_PER_GATE: the amodal detections that are not the same gate as a sighting in `taken` (aux_same_gate on
    each pose the detection carries: the pose head's head_t, the PnP's t, OpenCV camera frame -> body as
    aux_pose_observation converts it). A detection with neither pose stays (its sightings are tested in _aux).
    near_owner (DET_NET_AUX_NEAR_OWNER): also only a detection with a pose centre NEARER than the nearest sighting in `taken`
    (every pose it carries must be; one with no pose cannot show it and is not offered)."""
    out = []
    rmin = float("inf")
    if near_owner:
        for o in taken:
            q = getattr(o, "pos_body_xyz", None)
            if q is not None and np.asarray(q, float).reshape(-1).shape == (3,) and np.all(np.isfinite(q)):
                rmin = min(rmin, float(np.linalg.norm(np.asarray(q, float).reshape(-1))))
    for d in dets:
        same = False
        n_pose = 0
        for key in ("head_t", "t"):
            t = d.get(key)
            if t is None:
                continue
            t = np.asarray(t, float).reshape(-1)
            if t.shape != (3,) or not np.all(np.isfinite(t)):
                continue
            pb = gd._camera_pos_to_body(gd._cv_cam_to_module_cam(t))
            n_pose += 1
            if aux_same_gate(pb, taken, d_m) or (near_owner and not float(np.linalg.norm(np.asarray(pb, float))) < rmin):
                same = True
                break
        if near_owner and n_pose == 0:
            same = True
        if not same:
            out.append(d)
    return out


def _cv_to_body_rot(gd):
    """3x3: a vector in the OpenCV camera frame -> the body frame (gate_detector's tilt; no lever arm)."""
    ct, st = math.cos(gd.CAMERA_TILT), math.sin(gd.CAMERA_TILT)
    to_module = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    to_body = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    return to_body @ to_module


def aux_pose_observation(gd, d, img_w, img_h, upright=None, sigma_frac=0.0, publish_normal=True):
    """One amodal detection with its own pose -> (GateObservation, None), or (None, why). Range-trusted, method
    AUX_POSE_METHOD, the gate centre and normal in the body frame as v2's sightings carry them (_v2_observation's
    conversions), `external_pose_cov` = (cov_t in the body frame, normal sigma in rad), range_sigma_m the along-ray
    sigma, uv8 / vis8 the eight predicted corners (2 seen in the picture, 1 elsewhere, NaN behind the camera).
    NOTE: uv8 is the row's REGRESSED corners, which for a head pick (AUX_HEAD_METHOD) come from the head checkpoint's corner head, not
    from the published pose (t, R): bbox, area_px and reproj_error_px below are computed from them (ML_POSE_ESTIMATION.md, planned cleanup).
    sigma_frac > 0 (DET_NET_AUX_POSE_SIGMA_FRAC) adds (sigma_frac x range)^2 to every axis of the position covariance: the
    PnP's own covariance is the corners' noise only, not run7's range bias (0.3 m median at 2-3 m, closed loop 2026-10-23).
    publish_normal False (DET_NET_AUX_PUBLISH_NORMAL false): the sighting carries NO normal (a position fix only). The normal still
    passes the upright check here, but the map fusion neither scores the association with it nor fuses it as attitude
    (map_fusion.offer -> eskf.update_normal_body at a flat 5 deg). The fallback's rotations are 8-26 deg off on real 0185's stacked
    gate 9 (2.5-3.5 m, 40-70 deg oblique), and fused as attitude they pulled the estimate 0.3-0.4 m (diagnostics/2026-10-24_0185_stacked_gate)."""
    t = np.asarray(d["t"], float).reshape(3)
    R = np.asarray(d["R"], float).reshape(3, 3)
    cov_t = np.asarray(d["cov_t"], float).reshape(3, 3)
    if not np.all(np.isfinite(cov_t)):
        return None, "cov_t not finite"
    pos_body = np.asarray(gd._camera_pos_to_body(gd._cv_cam_to_module_cam(t)), float)
    normal_body = np.asarray(gd._camera_to_body(gd._cv_cam_to_module_cam(R[:, 2])), float)
    if not gd._upright_ok(normal_body, upright):
        return None, "normal tilted"
    B = _cv_to_body_rot(gd)
    cov_body = B @ (0.5 * (cov_t + cov_t.T)) @ B.T
    r = float(np.linalg.norm(pos_body))
    if sigma_frac > 0.0:
        cov_body = cov_body + np.eye(3) * (sigma_frac * r) ** 2
    u = pos_body / max(r, 1e-9)
    range_sigma = float(math.sqrt(max(float(u @ cov_body @ u), 0.0)))
    nd = d.get("cov_n_deg")
    n_sig = math.radians(float(nd)) if nd is not None and math.isfinite(float(nd)) else math.radians(5.0)
    uv = np.asarray(d["uv8"], float).reshape(8, 2).copy()
    flag = np.asarray(d["flag"], int).reshape(8)
    uv[flag == 3] = np.nan
    fin = np.all(np.isfinite(uv), axis=1)
    inpic = fin & (uv[:, 0] >= 0) & (uv[:, 0] <= img_w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= img_h - 1)
    vis8 = np.where(inpic & (flag == 2), 2, np.where(fin, 1, 0)).astype(int)
    K = np.asarray(gd.CAMERA_MATRIX, float)
    tz = max(float(t[2]), 0.05)            # the head's centre may be behind the camera (beside it, through the gate): its pixel is then nominal
    cu, cv_ = float(K[0, 0] * t[0] / tz + K[0, 2]), float(K[1, 1] * t[1] / tz + K[1, 2])
    if fin.any():
        p = np.clip(uv[fin], [0.0, 0.0], [img_w - 1.0, img_h - 1.0])
        bbox = (float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max()))
    else:
        x, y = min(max(cu, 0.0), img_w - 1.0), min(max(cv_, 0.0), img_h - 1.0)
        bbox = (x, y, x, y)
    area_px = float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
    # the fit's reprojection error on the corners seen in the picture (this camera; NaN when fewer than 2)
    reproj = reproj_max = None
    seen = inpic & (flag == 2)
    if seen.sum() >= 2:
        import cv2
        hi, ho = AUX_GATE_INNER_M / 2.0, AUX_GATE_OUTER_M / 2.0
        model = np.array([[-hi, -hi, 0], [hi, -hi, 0], [hi, hi, 0], [-hi, hi, 0],
                          [-ho, -ho, 0], [ho, -ho, 0], [ho, ho, 0], [-ho, ho, 0]], float)
        dist = gd._dist() if hasattr(gd, "_dist") else None
        proj, _ = cv2.projectPoints(model[seen], cv2.Rodrigues(R)[0], t.reshape(3, 1), K, dist)
        e = np.linalg.norm(proj.reshape(-1, 2) - uv[seen], axis=1)
        reproj, reproj_max = float(np.sqrt(np.mean(e ** 2))), float(e.max())
    o = gd.GateObservation(
        range_m=r, bearing_az_rad=math.atan2(pos_body[1], pos_body[0]), bearing_el_rad=math.atan2(pos_body[2], pos_body[0]),
        pos_body_xyz=pos_body, bbox_used=bbox, method=d.get("method", AUX_POSE_METHOD),
        normal_body_xyz=normal_body if publish_normal else None, corners_px=None,
        reproj_error_px=reproj, area_px=area_px, reliable=True, range_trusted=True, range_sigma_m=range_sigma,
        center_px=(cu, cv_), opening_center=True, pose_trusted=True, verdict="amodal", n_corners=int(fin.sum()),
        reproj_max_px=reproj_max)
    o.external_pose_cov = (cov_body, n_sig)
    o.uv8 = uv.astype(np.float32)
    o.vis8 = vis8
    o.localize_reason = "amodal %s pose: score %.3f, rel_sigma %.3f, range %.2f m, %d seen" % (
        "head" if d.get("method") == AUX_HEAD_METHOD else "pnp", float(d["score"]), float(d["rel_sigma"]), r, int(seen.sum()))
    o._aux_idx = int(d.get("idx", -1))
    o._aux_pub = dict(src="pose_head" if d.get("method") == AUX_HEAD_METHOD else "corner_pnp", idx=o._aux_idx, t=t, R=R, cov_t=cov_t,
                      cov_n_deg=None if nd is None else float(nd), rel_sigma=float(d["rel_sigma"]))
    return o, None


def aux_pose_uv8(gd, t, R, z_min=0.05):
    """(8, 2): the gate model's eight corners (inner TL TR BR BL, outer TL TR BR BL; AUX_GATE_*_M) at pose (t, R) (OpenCV camera frame)
    through this camera's lens, NaN where a corner is closer than z_min in depth -- the drawing of a PUBLISHED amodal pose (the logs'
    pub_uv8_proj). Not read by the estimate."""
    import cv2
    hi, ho = AUX_GATE_INNER_M / 2.0, AUX_GATE_OUTER_M / 2.0
    model = np.array([[-hi, -hi, 0], [hi, -hi, 0], [hi, hi, 0], [-hi, hi, 0],
                      [-ho, -ho, 0], [ho, -ho, 0], [ho, ho, 0], [-ho, ho, 0]], float)
    t = np.asarray(t, float).reshape(3)
    R = np.asarray(R, float).reshape(3, 3)
    z = (model @ R.T + t)[:, 2]
    dist = gd._dist() if hasattr(gd, "_dist") else None
    proj, _ = cv2.projectPoints(model, cv2.Rodrigues(R)[0], t.reshape(3, 1), np.asarray(gd.CAMERA_MATRIX, float), dist)
    uv = proj.reshape(8, 2).astype(float)
    uv[z <= z_min] = np.nan
    return uv


def aux_pick(dets, max_range_m=None, min_score=None):
    """The one amodal detection a frame may offer: accepted, range <= max_range_m, score >= min_score,
    the largest outer square (area of the predicted quad, in or out of the picture) of those."""
    max_range_m = AUX_MAX_RANGE_M if max_range_m is None else max_range_m
    min_score = AUX_MIN_SCORE if min_score is None else min_score
    best, best_a = None, -1.0
    for d in dets:
        if not (d["accepted"] and d["range_m"] <= max_range_m and d["score"] >= min_score):
            continue
        q = np.asarray(d["uv8"], float)[4:8]
        a = 0.5 * abs(float(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1))))
        if a > best_a:
            best, best_a = d, a
    return best


def aux_first_ok(cfg):
    """The test _aux's first pick applies to ONE row (aux_heads.AuxSource solves PnPs lazily until it passes): the pose
    publish's rule under DET_NET_AUX_POSE_PUBLISH, else aux_pick's. Read at call time (AUX_MIN_SCORE, AUX_MAX_RANGE_M)."""
    if getattr(cfg, "aux_pose_publish", False):
        return lambda r: aux_pose_pick([r], cfg.aux_rel_max, cfg.aux_pose_max_range_m, None, cfg.aux_pose_min_range_m) is not None
    return lambda r: aux_pick([r]) is not None


def aux_build_source(cfg):
    """DET_NET_AUX_ONBOARD's source (aux_heads), or NetConfigError. Its heads solve their geometry with THIS process's camera:
    gate_detector's CAMERA_MATRIX / DIST_COEFFS at the tap (the drone's calibration, what this stage and V3 use)."""
    import aux_heads
    import gate_detector as gd
    try:
        return aux_heads.build_source(cfg, pnp_min_score=AUX_MIN_SCORE, first_ok=aux_first_ok(cfg),
                                      camera=aux_heads.DroneCamera.from_detector(gd))
    except aux_heads.AuxConfigError as e:
        raise NetConfigError(str(e))


def aux_gate_corners(d, img, K, dist, upright=None):
    """One amodal detection -> v2's GateCorners: its SEEN corners (flag 2) inside the picture at vis 2,
    src 'amodal'; hidden, outside and behind-the-camera corners absent. The pose is v2's step 4."""
    import gate_corners_v2 as gc2
    import gate_v2_native as v2n
    h, w = img.shape[:2]
    uv = np.asarray(d["uv8"], np.float64)
    ok = (np.asarray(d["flag"]) == 2) & np.all(np.isfinite(uv), axis=1)
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
    uv8 = np.where(ok[:, None], uv, np.nan).astype(np.float32)
    pts = uv[ok]
    if len(pts) < 2:
        return None
    box = np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()], np.float64)
    cand = cand_for(uv8.astype(np.float64), box, -1000 - int(d.get("idx", 0)), float(d["score"]), w, h)
    cand.trace = ["amodal score %.4f" % d["score"]]
    g0 = gc2.GateCorners(uv8=uv8, vis8=np.where(ok, 2, 0).astype(int), src8=["amodal" if o else "none" for o in ok],
                         pose=None, pose_trusted=False, demoted=[], reasons=[], cand=cand)
    g0.centre_uv = None
    core = v2n._core_for(img, K=K, dist=dist)
    g = v2n._gc(core.pose_stage(g0, False, -1, "smc") if upright is None
                else core.pose_stage(g0, False, -1, "smc", upright.as_tuple()))
    g.cand = cand
    g.reasons = ["amodal: score %.4f, range %.2f m, %d seen corner(s)" % (d["score"], d["range_m"], int(ok.sum()))] \
        + list(g.reasons)
    return g


# ------------------------------------------------------------------ the mode ----------
def check_corners_v2(gd=None):
    """The net publishes through v2's chain: DET_CORNERS_V2 on (start_sequence derives it from the mode)."""
    if gd is None:
        import gate_detector as gd
    if not getattr(gd, "DET_CORNERS_V2", False):
        raise NetConfigError("--gate-detector learned publishes through v2's chain: DET_CORNERS_V2 must be on "
                             "(start_sequence derives it from the mode)")


def check_v2_module():
    """The net's corners become a pose in the C++ v2 module (step 4)."""
    try:
        import gate_v2_native
        gate_v2_native._native_module()
    except Exception as e:                   # noqa: BLE001
        raise NetConfigError("--gate-detector learned needs the C++ v2 module for the pose (step 4): %s" % e)


class LearnedStage:
    """--gate-detector learned on one GateDetector: the net, a detector instance of the same class
    for the net's publish chain (its own localize-filter tracks), the fallback decision, netdet."""

    def __init__(self, det, cfg=None, net=None):
        import gate_detector as gd
        self.cfg = cfg or NetConfig()
        if self.cfg.fallback not in FALLBACKS:
            raise NetConfigError("DET_NET_FALLBACK %r: one of %s" % (self.cfg.fallback, sorted(FALLBACKS)))
        self.fallback = FALLBACKS[self.cfg.fallback]()
        if getattr(self.cfg, "gap_fill_v2", False) and self.cfg.fallback != "gap":
            raise NetConfigError("DET_NET_GAP_FILL_V2 needs DET_NET_FALLBACK gap (it is %r)" % self.cfg.fallback)
        check_corners_v2(gd)
        self.net = net if net is not None else build_net(self.cfg)
        check_v2_module()
        self.engine8 = self.net.sha256[:8]
        self.sub = gd.make_net_publisher(det)
        self.n_frames = self.n_fallback = self.n_net = 0
        self.last = None
        # DET_NET_AUX_ONBOARD: the out-of-frame fallback's graph in this process (aux_heads); no PnP below AUX_MIN_SCORE,
        # the score neither pick takes. self.aux_last: this frame's call (None: not asked).
        self.aux = None
        self.aux_last = None
        if getattr(self.cfg, "aux_onboard", False):
            self.aux = aux_build_source(self.cfg)

    def observe(self, det, detections, img, upright=None):
        """The frame's published observations (the net's, or the fallback's); self.last = netdet."""
        import gate_detector as gd
        t0 = time.perf_counter()
        nf = self.net.infer(img)
        t1 = time.perf_counter()
        kw = dict(gd._ukw(upright))
        if getattr(self.cfg, "border_px", 0.0) > 0.0:        # DET_NET_BORDER_PX (0: as flown, the call unchanged)
            kw["border_px"] = self.cfg.border_px
        gcs = gate_corners(nf, img, gd.CAMERA_MATRIX, gd.DIST_COEFFS, self.cfg.corner_conf, **kw)
        if getattr(self.cfg, "trust_side_frac", 0.0) > 0.0:
            retrust_by_side(gcs, self.cfg.trust_side_frac, upright)
        sub = self.sub
        sub._v2_frame, sub._v2_gcs = img, gcs          # _v2_detect's memo: this frame's candidates ARE the net's
        try:
            net_obs = sub._far_bound(sub._v2_published(img, **gd._ukw(upright)))
        finally:
            sub._v2_frame = sub._v2_gcs = None
        for o in net_obs:
            # the sighting says it was the net's: 'v2+pnp' -> 'v2+net+pnp' (mapgate `method`). Still
            # 'v2+...', so map_fusion treats it as the v2 sighting it is (its pad bar, its v2 rules);
            # tagged AFTER the publish chain, whose x-ray test compares the method exactly.
            m = getattr(o, "method", None)
            if isinstance(m, str) and m.startswith("v2+") and not m.startswith(NET_METHOD):
                o.method = NET_METHOD + m[3:]
        if gd.NET_STACKED_RIGID:
            # DET_NET_STACKED_RIGID: gate 9 as one rigid object, from every instance's corners (the published
            # ones and the rest): its sighting added, the rows it contradicts replaced (gate_nine_stage)
            import gate_nine_stage
            net_obs = gate_nine_stage.apply(gd, net_obs, gcs, upright, suppress=gd.STACKED_RIGID_SUPPRESS)
        net_obs = net_publish_rule(net_obs, getattr(self.cfg, "require_gate", False),
                                   getattr(self.cfg, "bearing_min_score", 0.0))
        t2 = time.perf_counter()
        used, obs, t3 = "net", net_obs, t2
        if self.fallback.merge:
            first = det._observe_all_classical(det._classical_dets(detections, img, **gd._ukw(upright)),
                                               img_bgr=img, **gd._ukw(upright))
            v2_fill = None
            if self.fallback.name == "gap" and getattr(self.cfg, "gap_fill_v2", False):
                # DET_NET_GAP_FILL_V2: V1pV2's v2 arm runs too (_v2_published on det: its own candidates and
                # localize-filter tracks, the rows V1pV2 would merge), and gap_v2_fill keeps only its RANGED rows
                # on a blob where the net's row is published but not range-trusted -- the far gates the net fits
                # but its localize filter refuses (verdict 'uncertain', persistence, size/range disagreement;
                # sim sweep 2026-10-19). `first` is not touched.
                v2_fill = list(det._v2_published(img, **gd._ukw(upright)))
            # under --native-det the classical list comes from the C++ V1pV2 frame, which also leaves
            # v2's candidates on det: they are not this mode's (the net's are on self.sub)
            det._v2_frame_all = []
            obs = self.fallback.combine(gd, det, first, net_obs, getattr(sub, "_v2_frame_all", None) or net_obs, img,
                                        upright, **({} if v2_fill is None else dict(v2_fill=v2_fill)))
            used = self.fallback.name
            t3 = time.perf_counter()
            self.n_net += 1
        elif self.fallback.needed(len(nf), net_obs):
            obs = det._observe_all_v1pv2(detections, img, **gd._ukw(upright))
            used = "fallback"
            t3 = time.perf_counter()
            self.n_fallback += 1
        else:
            self.n_net += 1
        self.aux_last = None
        if getattr(self, "aux", None) is not None or AUX_SOURCE is not None:
            ask, taken = aux_asked(self.cfg, obs)
            if ask:
                obs = self._aux(det, img, obs, upright, taken=taken)
        self.last = dict(frame=self.n_frames, used=used, n_raw=nf.n_raw, n_inst=len(nf),
                         n_corners=int(sum(int(np.sum(np.asarray(g.vis8) > 0)) for g in gcs)),
                         n_pose=int(sum(1 for g in gcs if g.pose_trusted)), n_net_pub=len(net_obs), n_pub=len(obs),
                         top_score=float(nf.scores[0]) if len(nf) else float("nan"),
                         net_ms=(t1 - t0) * 1e3, pose_ms=(t2 - t1) * 1e3, fallback_ms=(t3 - t2) * 1e3,
                         engine=self.engine8)
        if self.aux_last is not None:
            # not a NETDET_FIELDS column (the logged topic is unchanged): the onboard fallback's call, for the tools
            self.last["aux_ms"], self.last["aux_n"] = self.aux_last["ms"], self.aux_last["n"]
        self.n_frames += 1
        return obs

    def _aux(self, det, img, obs, upright=None, taken=None):
        """The amodal fallback (self.aux on the board under DET_NET_AUX_ONBOARD, else AUX_SOURCE offline) on a frame with
        no ranged sighting: aux_pick's one detection through the net's chain on a publisher of its own; its sightings join `obs`.
        `taken` (DET_NET_AUX_PER_GATE, a frame WITH ranged sightings): those sightings; the detections of their gates are not
        offered (aux_free), and of the fallback's own sightings only a range-trusted one of another gate joins."""
        import gate_detector as gd
        src = getattr(self, "aux", None)
        if src is not None:
            try:
                dets = src(img)
            except Exception as e:                         # noqa: BLE001  a failed call: no fallback this frame, never a crash
                self.aux_last = dict(ms=float("nan"), n=0, error=repr(e)[:200])
                return obs
            self.aux_last = dict(ms=src.last_ms, n=len(dets))   # the head and its lazy PnPs (a later solve_all not included)
        else:
            dets = AUX_SOURCE()
        if taken:
            if hasattr(dets, "solve_all"):
                dets.solve_all()        # aux_heads' lazy PnPs: the same-gate test needs every row's pose
            dets = aux_free(gd, dets, taken, near_owner=bool(getattr(self.cfg, "aux_near_owner", False)))
        cfg = self.cfg
        if getattr(cfg, "aux_pose_publish", False):
            # DET_NET_AUX_HEAD_FIRST: the pose head's pick goes before run11's own PnP pose (same filters)
            def _head():
                if not getattr(cfg, "aux_head_pose", False):
                    return None
                return aux_head_pick(dets, cfg.aux_head_sig_max, cfg.aux_head_sig_big, cfg.aux_head_max_range_m,
                                     getattr(cfg, "aux_head_min_score", None), getattr(cfg, "aux_head_sig_rel", 0.0))

            def _pnp():
                return aux_pose_pick(dets, cfg.aux_rel_max, cfg.aux_pose_max_range_m, None, cfg.aux_pose_min_range_m)

            if getattr(cfg, "aux_head_first", False):
                dp = _head()
                if dp is None:
                    dp = _pnp()
            else:
                dp = _pnp()
                if dp is None:
                    dp = _head()
            if dp is not None:
                h, w = img.shape[:2]
                o, _why = aux_pose_observation(gd, dp, w, h, upright, getattr(cfg, "aux_pose_sigma_frac", 0.0),
                                               getattr(cfg, "aux_publish_normal", True))
                if o is not None and not (taken and aux_same_gate(o.pos_body_xyz, taken)):
                    out = list(obs) + [o]
                    out.sort(key=lambda x: x.area_px if x.area_px is not None else 0.0, reverse=True)
                    return out
        if hasattr(dets, "solve_all"):
            dets.solve_all()            # aux_heads' lazy PnPs: aux_pick below takes the largest of ALL rows that pass
        d = aux_pick(dets)
        if d is None:
            return obs
        g = aux_gate_corners(d, img, gd.CAMERA_MATRIX, gd.DIST_COEFFS, upright)
        if g is None:
            return obs
        if getattr(self.cfg, "trust_side_frac", 0.0) > 0.0:
            retrust_by_side([g], self.cfg.trust_side_frac, upright)
        if getattr(self, "sub_aux", None) is None:
            self.sub_aux = gd.make_net_publisher(det)
        sa = self.sub_aux
        sa._v2_frame, sa._v2_gcs = img, [g]
        try:
            aux = sa._far_bound(sa._v2_published(img, **gd._ukw(upright)))
        finally:
            sa._v2_frame = sa._v2_gcs = None
        for o in aux:
            m = getattr(o, "method", None)
            if isinstance(m, str) and m.startswith("v2+"):
                o.method = AUX_METHOD + m[3:]
            o._aux_idx = int(d.get("idx", -1))
            o._aux_pub = dict(src="corner_v2chain", idx=o._aux_idx)     # v2's pose stage posed it: its own corners_px / pos_body
        if taken:
            aux = [o for o in aux if getattr(o, "range_trusted", False) and not aux_same_gate(o.pos_body_xyz, taken)]
        if not aux:
            return obs
        out = list(obs) + list(aux)
        out.sort(key=lambda o: o.area_px if o.area_px is not None else 0.0, reverse=True)
        return out

    def stats(self):
        return dict(frames=self.n_frames, net=self.n_net, fallback=self.n_fallback,
                    fallback_frac=(self.n_fallback / self.n_frames) if self.n_frames else float("nan"))


# ------------------------------------------------------------------ PREFLIGHT ----------
def selftest(n=None, frame=None, cfg=None, worker=False):
    """Build the model (every refusal), check the C++ v2 module, time n inferences tap -> instances,
    run --frame. worker: the parameters are the detector worker's (PREFLIGHT's --params-file), so
    DET_CORNERS_V2 is checked too -- every refusal LearnedStage makes, before the arm. A dict; ok is
    False on a refusal or a p99 over DET_NET_LAT_P99_MS."""
    cfg = cfg or NetConfig()
    n = int(cfg.selftest_n if n is None else n)
    out = dict(ok=False, bar_ms=cfg.lat_p99_ms, n=n)
    try:
        if cfg.fallback not in FALLBACKS:
            raise NetConfigError("DET_NET_FALLBACK %r: one of %s" % (cfg.fallback, sorted(FALLBACKS)))
        if worker:
            check_corners_v2()
        net = build_net(cfg)
        check_v2_module()
        aux = None
        if getattr(cfg, "aux_onboard", False):         # DET_NET_AUX_ONBOARD: its refusals are the stage's too
            aux = aux_build_source(cfg)
    except NetConfigError as e:
        out["error"] = str(e)
        return out
    out["model"] = net.describe()
    if frame is not None:
        import cv2
        img = cv2.imread(frame, cv2.IMREAD_COLOR)
        if img is None:
            out["error"] = "--frame %s: not an image" % frame
            return out
    else:
        img = np.random.default_rng(0).integers(0, 256, (540, 960, 3), dtype=np.uint8)
    for _ in range(5):                                   # warm-up: allocation, autotuning, first touch
        net.infer(img)
    ms = []
    nf = None
    for _ in range(n):
        t0 = time.perf_counter()
        nf = net.infer(img)
        ms.append((time.perf_counter() - t0) * 1e3)
    ms = np.asarray(ms)
    out.update(p50_ms=float(np.percentile(ms, 50)), p99_ms=float(np.percentile(ms, 99)), max_ms=float(ms.max()),
               n_inst=len(nf), top_score=float(nf.scores[0]) if len(nf) else None,
               stages_ms={k: float(v) for k, v in nf.ms.items()})
    if aux is not None:
        # reported, not barred: the fallback runs only on frames with no ranged sighting
        for _ in range(5):
            aux(img)
        am = []
        for _ in range(max(1, n // 4)):
            rows = aux(img)
            am.append(aux.last_ms)
        am = np.asarray(am)
        out["aux"] = dict(model=aux.describe(), n=len(am), p50_ms=float(np.percentile(am, 50)),
                          p99_ms=float(np.percentile(am, 99)), max_ms=float(am.max()), n_rows=len(rows),
                          stages_ms={k: float(v) for k, v in aux.heads[0].last_ms.items()}, split=aux.last_split)
    out["ok"] = bool(out["p99_ms"] <= cfg.lat_p99_ms)
    if not out["ok"]:
        out["error"] = "tap -> corners p99 %.2f ms > DET_NET_LAT_P99_MS %.1f" % (out["p99_ms"], cfg.lat_p99_ms)
    return out


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="the learned detector's PREFLIGHT self-test")
    ap.add_argument("cmd", choices=["selftest"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--frame", default=None, help="a tap image (960x540 BGR) to run once and report")
    ap.add_argument("--params-file", default=None, help="params.export() rows as JSON (the worker's layers)")
    ap.add_argument("--run-config", default=None,
                    help="a run yaml (runs/archive/learned.yaml): its params: block, under --param")
    params.add_cli(ap)
    a = ap.parse_args(argv)
    if a.params_file:
        with open(a.params_file, encoding="utf-8") as fh:
            params.apply_export([tuple(r) for r in json.load(fh)])
    if a.run_config:
        import yaml
        with open(a.run_config, encoding="utf-8") as fh:
            params.override((yaml.safe_load(fh) or {}).get("params") or {}, "run config %s" % a.run_config)
    params.apply_cli(a)
    res = selftest(a.n, a.frame, worker=bool(a.params_file))
    print(json.dumps(res), flush=True)
    return 0 if res.get("ok") else 1         # PREFLIGHT reads the JSON line; a shell reads this


if __name__ == "__main__":
    sys.exit(main())
