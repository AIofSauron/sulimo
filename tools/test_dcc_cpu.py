"""test_dcc_cpu.py: native/gate_net/dcc_cpu.cpp (gnet::DccCpu, stage D: the RTMO head's DCC on the CPU for the NMS survivors) against
mmpose's own DCC.forward_test in torch, on random weights and random pose vectors, boxes and anchors:

  - a DCC built as the deployed net's head builds it (dcc_cfg of sim90_exposure_wide: 192-d pose vectors, 8 keypoints, 128 channels,
    192 / 256 bins, a SiLU GAU with s 128 and the added keypoint position encoding), random weights and BN statistics, then
    switch_to_deploy (the form the engine runs); its tensors written by tools/dcc_cpu.py write_dcc (the exporter's writer, which
    was tools/learned/export/dcc_cpu.py until 2026-12-08)
  - the C++ (native/gate_net/test/test_dcc_cpu.cpp run, built here with the live build's flags: -O3 -ffp-contract=off; and again
    with FMA contraction on AVX2, the form an aarch64 build's -ffp-contract=fast takes) within TOL_PX of torch's corners and of
    flight_client/gate_net.py dcc_forward (the numpy reference, float64); the numpy reference within TOL_PX of torch
  - the pool (3 threads) gives the serial result bit for bit
  - a truncated file and an anchor outside the priors are refused
  - the logits are made a few hundred (as the trained net's), so the softmax is peaked and the corners follow the bin encodings

Needs g++ (POSIX) and torch + mmpose (the rtmo conda env); skipped without them.
    ~/miniconda3/envs/rtmo/bin/python -m pytest -q tools/test_dcc_cpu.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "flight_client"))
sys.path.insert(0, os.path.join(REPO, "tools"))
GN = os.path.join(REPO, "native", "gate_net")
CXX = shutil.which("g++")
TOL_PX = 2e-2       # float32 against torch's float32 and the float64 numpy. These random weights are harsher than the trained net's (logits
                    # of ~500 like it, but random bin encodings: competing softmax peaks): torch's own float32 is ~1e-2 px off float64
                    # here, against 2e-4 on real frames (tools/learned/export/dcc_cpu_parity.py onnx: the acceptance, 0.05 px)
TOL_BIG_PX = 2e-2   # a 2000-3000 px box (bins 15 px apart, logits of a few hundred): float32 heat, against float64

pytestmark = pytest.mark.skipif(CXX is None or sys.platform.startswith("win"), reason="needs g++ (POSIX)")


def _torch_dcc(seed=0):
    torch = pytest.importorskip("torch")
    rh = pytest.importorskip("mmpose.models.heads.hybrid_heads.rtmo_head")
    torch.manual_seed(seed)
    d = rh.DCC(in_channels=192, num_keypoints=8, feat_channels=128, num_bins=(192, 256), spe_channels=128,
               gau_cfg=dict(s=128, expansion_factor=2, dropout_rate=0.0, drop_path=0.0, act_fn="SiLU", pos_enc="add"))
    with torch.no_grad():
        for p in d.parameters():
            p.copy_(torch.randn_like(p) * (0.5 if p.ndim < 2 else 1.0 / np.sqrt(p.shape[-1])))
        bn = d.pose_to_kpts[1]
        bn.running_mean.copy_(torch.randn_like(bn.running_mean) * 0.1)
        bn.running_var.copy_(torch.rand_like(bn.running_var) + 0.5)
        d.gau.ln.g.fill_(3.0)
        # heatmap logits of a few hundred, as the trained net's (a peaked softmax: the corners then follow the bin encodings closely, so
        # an error there shows; with small random logits the softmax is flat and hides it)
        d.x_fc.weight.mul_(20.0)
        d.y_fc.weight.mul_(20.0)
    d.eval()
    d.switch_to_deploy()
    return torch, d


def _inputs(n, seed=1, n_priors=1200):
    rng = np.random.default_rng(seed)
    pose = rng.normal(0, 1.0, (n, 192)).astype(np.float32)
    c = rng.uniform((20, 20), (620, 364), (n, 2))
    wh = rng.uniform(6, 300, (n, 2))
    box = np.concatenate([c - wh / 2, c + wh / 2], 1).astype(np.float32)
    anchor = rng.integers(0, n_priors, n)
    box[-2:] = [[-700, -200, 1500, 600], [100, -900, 400, 1300]]   # huge boxes (dcc_cpu.cpp's direct-sincos branch)
    return pose, box, anchor


def _priors():
    pts = [((x + 0.5) * s, (y + 0.5) * s) for s in (16, 32) for y in range(384 // s) for x in range(640 // s)]
    return np.asarray(pts, np.float32)


def _build(d, flags=("-ffp-contract=off",), name="test_dcc_cpu"):
    exe = os.path.join(d, name)
    subprocess.run([CXX, "-std=c++17", "-O3", *flags, "-DNDEBUG", "-pthread", os.path.join(GN, "test", "test_dcc_cpu.cpp"),
                    os.path.join(GN, "dcc_cpu.cpp"), "-o", exe], check=True, capture_output=True, text=True)
    return exe


def _run(exe, w, pose, box, anchor, threads=1):
    with tempfile.TemporaryDirectory() as d:
        fi, fo = os.path.join(d, "in.f32"), os.path.join(d, "out.f32")
        rows = np.concatenate([pose, box, anchor[:, None].astype(np.float32)], 1).astype("<f4")
        with open(fi, "wb") as fh:
            fh.write(np.int32(len(pose)).tobytes() + rows.tobytes())
        r = subprocess.run([exe, "run", w, fi, fo, str(threads)], capture_output=True, text=True, timeout=120)
        if r.returncode:
            raise RuntimeError(r.stderr)
        return np.fromfile(fo, "<f4").reshape(-1, 8, 2)


def _weights(d, dcc):
    import dcc_cpu
    head = SimpleNamespace(dcc=dcc, flatten_priors=__import__("torch").from_numpy(_priors()), bbox_padding=1.25)
    T, S = dcc_cpu.dcc_records(head)
    S.update(onnx_sha256="0" * 64, source="tools/test_dcc_cpu.py random weights")
    w = os.path.join(d, "w.dcc")
    dcc_cpu.write_dcc(w, T, S)
    return w


def test_cpp_dcc_matches_torch_deploy_forward_test():
    torch, dcc = _torch_dcc()
    import gate_net as gn
    from mmpose.structures.bbox import bbox_xyxy2cs
    with tempfile.TemporaryDirectory() as d:
        exe = _build(d)
        w = _weights(d, dcc)
        pose, box, anchor = _inputs(64)
        pr = torch.from_numpy(_priors())
        cs = torch.cat(bbox_xyxy2cs(torch.from_numpy(box)[None], 1.25), dim=-1)
        with torch.no_grad():
            ref = dcc.forward_test(torch.from_numpy(pose)[None], cs, pr[torch.from_numpy(anchor)][None]).reshape(-1, 8, 2).numpy()
        got = _run(exe, w, pose, box, anchor)
        npy = gn.dcc_forward(gn.read_dcc(w), pose, box, anchor)
        # the image-sized boxes (all but the last two): torch, the C++ and numpy agree to TOL_PX. The two huge boxes (scales of 2-3000 px):
        # torch's own float32 is off there (its bin angles reach ~3000 rad, an ulp of 2.4e-4), so the C++ is held to the float64 numpy
        nb = len(pose) - 2
        e_ct, e_cn, e_nt = (float(np.abs(u[:nb] - v[:nb]).max()) for u, v in ((got, ref), (got, npy), (npy, ref)))
        e_big = float(np.abs(got[nb:] - npy[nb:]).max())
        print("image-sized boxes: C++ vs torch %.2e px, C++ vs numpy (float64) %.2e, numpy vs torch %.2e; huge boxes C++ vs numpy %.2e"
              % (e_ct, e_cn, e_nt, e_big))
        assert np.isfinite(got).all()
        assert e_ct < TOL_PX and e_cn < TOL_PX and e_nt < TOL_PX
        assert e_big < TOL_BIG_PX
        if subprocess.run([CXX, "-march=x86-64-v3", "-E", "-x", "c++", os.devnull], capture_output=True).returncode == 0 and                 "avx2" in open("/proc/cpuinfo").read():
            fma = _run(_build(d, ("-march=x86-64-v3", "-ffp-contract=fast"), "test_dcc_cpu_fma"), w, pose, box, anchor)
            e_f = float(np.abs(fma[:nb] - npy[:nb]).max())
            print("FMA build vs numpy %.2e" % e_f)
            assert e_f < TOL_PX and float(np.abs(fma[nb:] - npy[nb:]).max()) < TOL_BIG_PX
        # the corners move with the inputs (not a constant): a different pose vector gives different corners
        assert np.abs(got[0] - got[1]).max() > 0.1
        # the pool: the serial result exactly
        assert np.array_equal(_run(exe, w, pose, box, anchor, threads=3), got)
        # one instance at a time: the batch's result exactly (no state carried between instances)
        assert np.array_equal(_run(exe, w, pose[5:6], box[5:6], anchor[5:6]), got[5:6])


def test_cpp_dcc_refuses_bad_inputs():
    _, dcc = _torch_dcc(seed=2)
    with tempfile.TemporaryDirectory() as d:
        exe = _build(d)
        w = _weights(d, dcc)
        pose, box, anchor = _inputs(2)
        with pytest.raises(RuntimeError, match="outside"):
            _run(exe, w, pose, box, np.array([0, 1200]))
        bad = os.path.join(d, "bad.dcc")
        with open(w, "rb") as fh, open(bad, "wb") as fo:
            fo.write(fh.read()[:5000])
        with pytest.raises(RuntimeError, match="truncated"):
            _run(exe, bad, pose, box, anchor)
