#!/usr/bin/env python3
"""Stage D (docs/architecture/light-mainnet-design.md): the RTMO head's DCC off the engine, onto the CPU for the NMS survivors.
Offline tooling, used by export_head_size.py --dcc-cpu:

  dcc_records(head)    the DCC's tensors in their switch_to_deploy form (pose_to_kpts with the BN folded, the GAU's gamma / beta with
                       the keypoint position encoding folded into beta, the bin encodings' Linears, dim_t, the bins) plus the head's
                       priors (the anchors' grid points) and the scalars of the forward (ln scale / eps / g, sqrt s, softmax eps, the
                       box padding, the heatmap clamp)
  write_dcc(path, ..)  the .dcc file native/gate_net/dcc_cpu.hpp reads (format there; flight_client/gate_net.py read_dcc reads it back)
  pose_head(model)     the head-only graph's wrapper that stops at the head's convs: scores (1, N), bboxes (1, N, 4), kpt_scores
                       (1, N, 8), pose (1, N, P), every output as the current head-only graph computes it (export_head_size.HeadOnly)
  topk_rows(in, out, K)  that graph -> its K best-scoring rows (TopK of the scores, the indices sorted ascending, each output gathered:
                       topk_head.py's index nodes, so the rows and their order are the top-K graph's), plus anchor_idx (1, K) float32

Adapted from MMPose's rtmo_head.py (Apache-2.0, OpenMMLab; THIRD_PARTY_NOTICES.md). RTMO: arXiv:2312.07526.

Why the top-K form and not all 1200 rows: the decode's input (scores, boxes, the anchors and their order) is then the deployed
top-K graph's, built by the same TopK / sort nodes, so the instance selection is unchanged by construction; and the engine copies
K x 205 floats to the host instead of 1200 x 205.
"""
import struct

import numpy as np

MAGIC = b"AIGPDCC1"


def dcc_records(head):
    """head: a deploy-switched (or not: the same tensors are formed) mmpose RTMOHead -> ({name: float32 array}, {name: str})"""
    import math
    import torch
    from mmpose.models.heads.hybrid_heads import rtmo_head as rh
    d = head.dcc
    t = lambda x: np.ascontiguousarray(x.detach().cpu().numpy().astype(np.float32))  # noqa: E731
    T, Sx = {}, {}
    p2k = d.pose_to_kpts
    if isinstance(p2k, torch.nn.Sequential):           # not deploy-switched: fold the BN as _convert_pose_to_kpts does
        fc, bn = p2k
        std = (bn.running_var + bn.eps).sqrt()
        T["p2k_w"] = t(fc.weight * (bn.weight / std).unsqueeze(1))
        T["p2k_b"] = t(bn.bias + (fc.bias - bn.running_mean) * bn.weight / std)
    else:
        T["p2k_w"], T["p2k_b"] = t(p2k.weight), t(p2k.bias)
    g = d.gau
    T["ln_g"] = t(g.ln.g.reshape(-1))
    T["ln_scale"] = np.array([g.ln.scale], np.float32)
    T["ln_eps"] = np.array([g.ln.eps], np.float32)
    T["uv_w"] = t(g.uv.weight)
    if g.uv.bias is not None:
        T["uv_b"] = t(g.uv.bias)
    K = d.num_keypoints
    pe = d.pos_enc if hasattr(d, "pos_enc") else torch.zeros(K, g.s)
    T["gamma_q"], T["gamma_k"] = t(g.gamma[0]), t(g.gamma[1])
    T["beta_q"] = t(g.beta[0][None] + pe)
    T["beta_k"] = t(g.beta[1][None] + pe)
    T["o_w"] = t(g.o.weight)
    if g.o.bias is not None:
        T["o_b"] = t(g.o.bias)
    if g.shortcut:
        T["res_scale"] = t(g.res_scale.scale)
    for a in ("x", "y"):
        fc = getattr(d, a + "_fc")
        T[a + "_fc_w"], T[a + "_fc_b"] = t(fc.weight), t(fc.bias)
        T[a + "_bins"] = t(getattr(d, a + "_bins"))
    T["dim_t"] = t(d.spe.dim_t)
    pr = head.flatten_priors
    T["priors"] = t(pr[:, :2])
    T["sqrt_s"] = np.array([g.sqrt_s], np.float32)
    T["softmax_eps"] = np.array([rh.EPS], np.float32)
    T["bbox_padding"] = np.array([head.bbox_padding], np.float32)
    T["hm_clamp"] = np.array([5e4], np.float32)        # DCC._apply_softmax's clamp
    act = type(g.act_fn).__name__
    if act not in ("SiLU", "ReLU"):
        raise SystemExit("dcc_records: the GAU's activation %s is neither SiLU nor ReLU" % act)
    Sx["act"] = act
    if getattr(g, "dropout_rate", 0.0) or not math.isclose(float(g.sqrt_s), math.sqrt(g.s)):
        raise SystemExit("dcc_records: a GAU with dropout or sqrt_s != sqrt(s) is not the deploy form this writes")
    if g.pos_enc not in ("add", "none"):
        raise SystemExit("dcc_records: GAU pos_enc %r (only 'add' is folded into beta)" % g.pos_enc)
    return T, Sx


def write_dcc(path, tensors, strings):
    with open(path, "wb") as fh:
        fh.write(MAGIC + struct.pack("<II", 1, len(tensors) + len(strings)))
        for k, v in tensors.items():
            v = np.ascontiguousarray(np.asarray(v, "<f4"))
            nb = k.encode()
            fh.write(struct.pack("<II", 0, len(nb)) + nb + struct.pack("<I", v.ndim) + struct.pack("<%dI" % v.ndim, *v.shape))
            fh.write(v.tobytes())
        for k, v in strings.items():
            nb, vb = k.encode(), v.encode()
            fh.write(struct.pack("<II", 1, len(nb)) + nb + struct.pack("<I", len(vb)) + vb)


def pose_head(model):
    """the wrapper (an nn.Module) whose graph stops at the head's convs"""
    import torch

    class PoseHead(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.register_buffer("priors", m.head.flatten_priors.clone())
            self.register_buffer("stride", m.head.flatten_stride.clone())

        def forward(self, x):
            h = self.m.head
            feats = self.m.extract_feat(x)
            cls_scores, bbox_preds, _, kpt_vis, pose_vecs = h.head_module(feats)[:5]
            scores = h._flatten_predictions(cls_scores).sigmoid()
            bboxes = h.decode_bbox(h._flatten_predictions(bbox_preds), self.priors, self.stride)
            vis = h._flatten_predictions(kpt_vis).sigmoid()
            pv = h._flatten_predictions(pose_vecs)
            n = self.priors.shape[0]
            return scores.reshape(1, n), bboxes.reshape(1, n, 4), vis.reshape(1, n, 8), pv.reshape(1, n, pv.shape[-1])

    return PoseHead(model).eval()


POSE_OUTS = ("scores", "bboxes", "kpt_scores", "pose")


def topk_rows(inp, out, K):
    import onnx
    from onnx import helper, numpy_helper, shape_inference, TensorProto
    m = shape_inference.infer_shapes(onnx.load(inp))
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    dims = {}
    for o in g.output:
        dims[o.name] = [d.dim_value for d in o.type.tensor_type.shape.dim]
    for o in POSE_OUTS:
        if o not in prod:
            raise SystemExit("topk_rows: %s has no output %s" % (inp, o))
        prod[o].output[list(prod[o].output).index(o)] = o + "_full"
    g.initializer.append(numpy_helper.from_array(np.array([K], np.int64), "topk_K"))
    g.initializer.append(numpy_helper.from_array(np.array([K], np.int64), "topk_flat"))
    new = [
        helper.make_node("TopK", ["scores_full", "topk_K"], ["topk_val", "topk_idx"], name="/topk/TopK", axis=1, largest=1, sorted=1),
        helper.make_node("Cast", ["topk_idx"], ["topk_idx_f"], name="/topk/CastF", to=TensorProto.FLOAT),
        helper.make_node("TopK", ["topk_idx_f", "topk_K"], ["topk_sidx_f", "topk_pos"], name="/topk/Sort", axis=1, largest=0, sorted=1),
        helper.make_node("Cast", ["topk_sidx_f"], ["topk_sidx"], name="/topk/CastI", to=TensorProto.INT64),
        helper.make_node("Reshape", ["topk_sidx", "topk_flat"], ["topk_i"], name="/topk/Flat"),
        helper.make_node("Cast", ["topk_sidx"], ["anchor_idx"], name="/topk/IdxF", to=TensorProto.FLOAT),
    ]
    for o in POSE_OUTS:
        new.append(helper.make_node("Gather", [o + "_full", "topk_i"], [o], name="/topk/Gather_out_" + o, axis=1))
    g.node.extend(new)
    P = dims["pose"][-1]
    del g.output[:]
    g.output.extend([
        helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, K]),
        helper.make_tensor_value_info("bboxes", TensorProto.FLOAT, [1, K, 4]),
        helper.make_tensor_value_info("kpt_scores", TensorProto.FLOAT, [1, K, 8]),
        helper.make_tensor_value_info("pose", TensorProto.FLOAT, [1, K, P]),
        helper.make_tensor_value_info("anchor_idx", TensorProto.FLOAT, [1, K]),
    ])
    del g.value_info[:]
    m2 = shape_inference.infer_shapes(m)
    onnx.checker.check_model(m2)
    onnx.save(m2, out)
    print("topk_rows: K %d -> %s" % (K, out))
