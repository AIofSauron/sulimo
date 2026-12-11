#!/usr/bin/env python3
"""The learned detector's TensorRT engine: built where it runs, with its sha256 sidecar.

An engine is per TensorRT version and per GPU: the Orin's is built ON THE ORIN from the ONNX graph,
never copied from a laptop (docs/learned/RUNTIME.md section 3).

    # on the board (JetPack 6.2: trtexec at /usr/src/tensorrt/bin/trtexec)
    python3 ~/target/net_engine.py build ~/models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx --decode rtmo_dcc_cpu
        (ml_gsc's main net since 2026-11-23; X below is its name without .onnx)
        -> ~/models/learned/X.engine          the FP16 engine (its .dcc copied beside it)
           ~/models/learned/X.engine.json     its sidecar (below)
           ~/models/learned/timing.cache      trtexec's timing cache, reused
           ~/models/learned/X.engine.log      the build's own output
    python3 ~/target/net_engine.py check ~/models/learned/X.engine
        the sidecar's sha256 against the file, the TensorRT version it was built by against the one
        loaded, deserialisation and the tensor shapes against DET_NET_DECODE (exit 1 on any)

    # on a laptop with TensorRT's Python wheel and no trtexec (WSL: docs/learned/RUNTIME.md section 5)
    python3 onboard/net_engine.py build models/learned/X.onnx --out models/learned/X.laptop.engine --builder python

THE SIDECAR <engine>.json -- what flight_client/gate_net.py's check_sha and TrtCornerNet refuse on:
  sha256          the engine file's                      onnx, onnx_sha256   the graph it was built from
  trt_version     the TensorRT that built it ("10.3.0")   device              the GPU it was built on
  precision       fp16                                    builder             trtexec | python
  input           [1, 3, H, W]                            built_by_command    the command line
The board has no clock, so there is no timestamp; the ONNX sha says which model it is.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(REPO, "flight_client"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TRTEXEC_PLACES = ("/usr/src/tensorrt/bin/trtexec", "/usr/local/tensorrt/bin/trtexec")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def onnx_input_shape(onnx_path):
    """[1, 3, H, W] of the graph's one input, read with the onnx package when present, else None."""
    try:
        import onnx
    except ImportError:
        return None
    m = onnx.load(onnx_path, load_external_data=False)
    d = m.graph.input[0].type.tensor_type.shape.dim
    return [int(x.dim_value) for x in d]


def find_trtexec(arg):
    if arg:
        return arg if os.path.exists(arg) else None
    for p in TRTEXEC_PLACES:
        if os.path.exists(p):
            return p
    return shutil.which("trtexec")


def runtime_info():
    """(trt_version, device) from the module the flight runs, else from the Python wheel."""
    try:
        import _gate_net_native as gnn
        return gnn.trt_version(), None
    except ImportError:
        pass
    try:
        import tensorrt as trt
        return trt.__version__, None
    except ImportError:
        return None, None


HEAVY = ("CONVOLUTION", "DECONVOLUTION", "MATRIX_MULTIPLY")


def tail_layers(net):
    """The graph's DECODE TAIL: every layer that reaches an output without passing through a
    convolution or a matmul -- the anchor / prior arithmetic that turns the last convs' raw
    regressions into pixels -- and the heavy layers that feed it (the boundary). Returns
    (tail names, boundary names). In FP16 that arithmetic rounds a coordinate to FP16's step,
    0.25 px in [256, 512) and 0.5 px in [512, 1024); --fp32-tail pins it to FP32 (layer precision
    and output type, the boundary's output type FP32; the convolutions stay FP16).
    MEASURED (laptop RTX 4090, TensorRT 10.3, 40 frames of 0185 + 0044, FP16 engine against ORT
    FP32, corners in 640x384 px): YOLOv8s-Pose p99 1.73 -> 1.09, max 2.36 -> 2.36; RTMO I8 p99
    0.40 -> 0.41, max 0.70 -> 0.96. Most of FP16's corner error is the network's own, not the tail's,
    so the option is OFF by default (it buys YOLO's p99 something and RTMO nothing)."""
    import tensorrt as trt
    prod = {}
    for i in range(net.num_layers):
        L = net.get_layer(i)
        for j in range(L.num_outputs):
            prod[L.get_output(j).name] = L
    heavy = tuple(getattr(trt.LayerType, h) for h in HEAVY)
    tail, bound, seen = [], [], set()
    stack = [net.get_output(i).name for i in range(net.num_outputs)]
    while stack:
        L = prod.get(stack.pop())
        if L is None or L.name in seen:
            continue
        seen.add(L.name)
        if L.type in heavy:
            bound.append(L.name)
            continue
        tail.append(L.name)
        for j in range(L.num_inputs):
            t = L.get_input(j)
            if t is not None:
                stack.append(t.name)
    return tail, bound


def _pinnable(L):
    import tensorrt as trt
    return L.type not in (trt.LayerType.SHAPE, trt.LayerType.CONSTANT) and all(
        L.get_output(j).dtype in (trt.float32, trt.float16) for j in range(L.num_outputs))


def _parse(onnx_path, logger):
    import tensorrt as trt
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    with open(onnx_path, "rb") as fh:
        if not parser.parse(fh.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise SystemExit("the ONNX does not parse: %s" % errs)
    return builder, net, parser


def _pin_tail(net):
    """Pin tail_layers() to FP32 on a parsed network; returns (pinned tail names, boundary names)."""
    import tensorrt as trt
    tail, bound = tail_layers(net)
    by = {net.get_layer(i).name: net.get_layer(i) for i in range(net.num_layers)}
    pin = [n for n in tail if _pinnable(by[n])]     # shapes / ints / bools carry no precision
    for n in pin:
        by[n].precision = trt.float32
        for j in range(by[n].num_outputs):
            by[n].set_output_type(j, trt.float32)
    for n in bound:
        for j in range(by[n].num_outputs):
            by[n].set_output_type(j, trt.float32)
    return pin, bound


def trtexec_tail_args(onnx_path):
    """The same pinning as trtexec options, from the network the Python API parses (JetPack ships
    the Python TensorRT beside trtexec): --precisionConstraints=obey --layerPrecisions --layerOutputTypes."""
    import tensorrt as trt
    _b, net, _p = _parse(onnx_path, trt.Logger(trt.Logger.ERROR))
    tail, bound = tail_layers(net)
    by = {net.get_layer(i).name: net.get_layer(i) for i in range(net.num_layers)}
    pin = [n for n in tail if _pinnable(by[n])]
    for n in pin + bound:
        if "," in n or ":" in n:
            raise SystemExit("layer name %r cannot go on a trtexec command line: use --builder python" % n)
    return (["--precisionConstraints=obey", "--layerPrecisions=" + ",".join("%s:fp32" % n for n in pin),
             "--layerOutputTypes=" + ",".join("%s:fp32" % n for n in pin + bound)],
            dict(tail_layers_fp32=len(pin), boundary_outputs_fp32=len(bound)))


def build_trtexec(trtexec, onnx_path, engine, cache, log_path, extra, precision="fp16", fp32_tail=False):
    tail = []
    build_trtexec.tail = None
    if precision == "fp16" and fp32_tail:
        tail, build_trtexec.tail = trtexec_tail_args(onnx_path)
    prec = {"fp16": ["--fp16"], "int8": ["--fp16", "--int8"], "fp32": ["--noTF32"]}[precision]
    cmd = [trtexec, "--onnx=%s" % onnx_path, "--saveEngine=%s" % engine] + prec + [
           "--timingCacheFile=%s" % cache, "--useCudaGraph", "--avgRuns=200", "--duration=10"] + tail + list(extra)
    with open(log_path, "w", encoding="utf-8") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    text = open(log_path, encoding="utf-8", errors="replace").read()
    if r.returncode != 0 or not os.path.exists(engine):
        raise SystemExit("trtexec failed (exit %d): see %s" % (r.returncode, log_path))
    m = re.search(r"TensorRT version: (\d+)\.(\d+)\.(\d+)", text)
    ver = "%s.%s.%s" % m.groups() if m else None
    if ver is None:
        m = re.search(r"\[TensorRT v(\d+)(\d\d)(\d\d)\]", text)       # "[TensorRT v100300]"
        ver = "%d.%d.%d" % tuple(int(g) for g in m.groups()) if m else None
    dev = re.search(r"Selected Device: (.+)", text)
    lat = re.search(r"Latency: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, median = ([\d.]+) ms, "
                    r"percentile\(90%\) = ([\d.]+) ms, percentile\(95%\) = ([\d.]+) ms, percentile\(99%\) = ([\d.]+) ms",
                    text)
    bench = None
    if lat:
        mn, mx, mean, med, p90, p95, p99 = (float(x) for x in lat.groups())
        bench = dict(min_ms=mn, max_ms=mx, mean_ms=mean, median_ms=med, p90_ms=p90, p95_ms=p95, p99_ms=p99,
                     note="trtexec --useCudaGraph, GPU compute + copies of the bare engine; not tap -> corners")
    return cmd, ver, dev.group(1).strip() if dev else None, bench


def build_python(onnx_path, engine, cache, log_path, precision="fp16", fp32_tail=False):
    """The TensorRT Python builder: FP16 (--fp32-tail: the decode tail in FP32, tail_layers), a
    timing cache, the static shape of the graph."""
    import tensorrt as trt
    lines = []

    class Log(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)

        def log(self, sev, msg):
            lines.append("[%s] %s" % (sev, msg))

    logger = Log()
    builder, net, parser = _parse(onnx_path, logger)
    build_python.input_shape = [int(x) for x in net.get_input(0).shape]
    cfg = builder.create_builder_config()
    build_python.tail = None
    if precision in ("fp16", "int8"):
        cfg.set_flag(trt.BuilderFlag.FP16)
        if precision == "int8":
            # explicit quantization: INT8 only where the graph has Q/DQ (tools/learned/export/int8_qdq.py), FP16 elsewhere
            cfg.set_flag(trt.BuilderFlag.INT8)
        if fp32_tail:
            pin, bound = _pin_tail(net)
            cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            build_python.tail = dict(tail_layers_fp32=len(pin), boundary_outputs_fp32=len(bound))
    else:
        cfg.clear_flag(trt.BuilderFlag.TF32)      # fp32 means fp32: TF32 matmuls are on by default
    blob = open(cache, "rb").read() if os.path.exists(cache) else b""
    tc = cfg.create_timing_cache(blob)
    cfg.set_timing_cache(tc, ignore_mismatch=False)
    ser = builder.build_serialized_network(net, cfg)
    if ser is None:
        raise SystemExit("the build failed: %s" % lines[-5:])
    with open(engine, "wb") as fh:
        fh.write(bytes(ser))
    with open(cache, "wb") as fh:
        fh.write(bytes(cfg.get_timing_cache().serialize()))
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    tag = precision + ("+fp32-tail" if build_python.tail else "")
    return ["tensorrt.Builder (python)", onnx_path, tag], trt.__version__, None, None


def write_sidecar(engine, onnx_path, ver, dev, builder, cmd, shape, bench=None, precision="fp16", tail=None):
    sc = dict(sha256=sha256_file(engine), onnx=os.path.abspath(onnx_path) if onnx_path else None,
              onnx_sha256=sha256_file(onnx_path) if onnx_path and os.path.exists(onnx_path) else None,
              trt_version=ver, device=dev, precision=precision, builder=builder, input=shape,
              built_by_command=" ".join(cmd) if cmd else None, fp32_tail=tail)
    if bench:
        sc["trtexec_bench"] = bench
    # the model's own sidecar (X.onnx.json: label_pixel_convention, the measured corner biases, ...) goes with it: the
    # runtime refuses an engine whose sidecar does not name its label convention (gate_net.label_shift_canvas)
    src = (onnx_path + ".json") if onnx_path else None
    if src and os.path.isfile(src):
        with open(src, encoding="utf-8") as fh:
            for k, v in json.load(fh).items():
                sc.setdefault(k, v)
    with open(engine + ".json", "w", encoding="utf-8") as fh:
        json.dump(sc, fh, indent=1)
    return sc


def check(engine, decode, input_wh):
    """Every refusal TrtCornerNet makes, plus one inference: the PREFLIGHT check, by hand."""
    import gate_net
    cfg = gate_net.NetConfig(DET_NET_ENGINE=os.path.abspath(engine), DET_NET_BACKEND="trt", DET_NET_DECODE=decode,
                             DET_NET_INPUT_W=input_wh[0], DET_NET_INPUT_H=input_wh[1], DET_NET_ENGINE_SHA256=None)
    net = gate_net.build_net(cfg)
    return net.describe()


def use_trt_root(root):
    """TensorRT's pip wheels from one directory, without PYTHONPATH or LD_LIBRARY_PATH: the directory first on sys.path and
    the CUDA runtime, nvinfer, its plugins and the ONNX parser loaded by their full paths (RTLD_GLOBAL), so the bindings'
    own dlopen of each soname finds the library already loaded."""
    import ctypes
    import glob
    root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isdir(os.path.join(root, "tensorrt_libs")):
        raise SystemExit("--trt-root %s: no tensorrt_libs/ there (the wheels' layout, docs/learned/RUNTIME.md section 5)" % root)
    sys.path.insert(0, root)
    for pat in ("nvidia/cuda_runtime/lib/libcudart.so*", "tensorrt_libs/libnvinfer.so*", "tensorrt_libs/libnvinfer_plugin.so*",
                "tensorrt_libs/libnvonnxparser.so*"):
        for f in sorted(glob.glob(os.path.join(root, pat))):
            ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="ONNX -> FP16 engine + sidecar (+ timing cache)")
    b.add_argument("onnx")
    b.add_argument("--out", default=None, help="the engine (default: the ONNX's name, .engine)")
    b.add_argument("--cache", default=None, help="the timing cache (default: timing.cache beside the engine)")
    b.add_argument("--builder", choices=("auto", "trtexec", "python"), default="auto")
    b.add_argument("--trtexec", default=None)
    b.add_argument("--decode", default="rtmo_head",
                   help="DET_NET_DECODE, for the check after the build (rtmo_head, yolo_head, rtmo_dcc_cpu: a stage-D graph, "
                        "export_head_size.py --dcc-cpu, whose X.onnx.dcc is copied beside the engine); none: an auxiliary head (aux_heads), no check")
    b.add_argument("--precision", choices=("fp16", "int8", "fp32"), default="fp16",
                   help="fp16 flies; int8: FP16 plus INT8 where the graph carries Q/DQ (tools/learned/export/int8_qdq.py, explicit "
                        "quantization; a graph without Q/DQ builds as fp16); fp32 only to separate FP16's numerics from the "
                        "runtime's in an equivalence test")
    b.add_argument("--fp32-tail", action="store_true",
                   help="the decode tail in FP32 (tail_layers; measured: YOLO's corner p99 down a third, RTMO's unchanged)")
    b.add_argument("--trtexec-arg", action="append", default=[], help="one more trtexec option (repeatable)")
    s = sub.add_parser("sidecar", help="write the sidecar of an engine built elsewhere (by hand)")
    s.add_argument("engine")
    s.add_argument("--onnx", default=None)
    c = sub.add_parser("check", help="the engine against its sidecar and this runtime")
    c.add_argument("engine")
    c.add_argument("--decode", default="rtmo_head")
    c.add_argument("--input", default="640x384")
    ap.add_argument("--trt-root", default=None,
                    help="a TensorRT installed as pip wheels in one directory (DIR/tensorrt, DIR/tensorrt_libs, "
                         "DIR/nvidia/cuda_runtime; a laptop's /opt/trt103): put on this process's import path and its "
                         "libraries loaded from there. No environment variable (PYTHONPATH / LD_LIBRARY_PATH) is needed")
    a = ap.parse_args(argv)
    if a.trt_root:
        use_trt_root(a.trt_root)

    if a.cmd == "build":
        onnx_path = os.path.abspath(os.path.expanduser(a.onnx))
        if not os.path.exists(onnx_path):
            raise SystemExit("no such ONNX: %s" % onnx_path)
        engine = os.path.abspath(os.path.expanduser(a.out or os.path.splitext(onnx_path)[0] + ".engine"))
        cache = os.path.abspath(os.path.expanduser(a.cache or os.path.join(os.path.dirname(engine), "timing.cache")))
        log_path = engine + ".log"
        shape = onnx_input_shape(onnx_path)
        build_python.input_shape = None
        builder = a.builder
        trtexec = find_trtexec(a.trtexec)
        if builder == "auto":
            builder = "trtexec" if trtexec else "python"
        if builder == "trtexec":
            if not trtexec:
                raise SystemExit("no trtexec (%s, PATH): --builder python, or --trtexec PATH" % ", ".join(TRTEXEC_PLACES))
            cmd, ver, dev, bench = build_trtexec(trtexec, onnx_path, engine, cache, log_path, a.trtexec_arg, a.precision,
                                                 a.fp32_tail)
            tail = build_trtexec.tail
        else:
            cmd, ver, dev, bench = build_python(onnx_path, engine, cache, log_path, a.precision, a.fp32_tail)
            tail = build_python.tail
        rv, _ = runtime_info()
        if ver is None:
            ver = rv
        shape = shape or build_python.input_shape
        sc = write_sidecar(engine, onnx_path, ver, dev, builder, cmd, shape, bench, a.precision, tail)
        if os.path.isfile(onnx_path + ".aux.json"):
            # an auxiliary head's spec (flight_client/aux_heads.py) goes beside its engine
            shutil.copyfile(onnx_path + ".aux.json", engine + ".aux.json")
        if os.path.isfile(onnx_path + ".dcc"):
            # a stage-D graph's DCC weights (export_head_size.py --dcc-cpu; decode rtmo_dcc_cpu reads <engine>.dcc)
            shutil.copyfile(onnx_path + ".dcc", engine + ".dcc")
            if a.decode not in ("rtmo_dcc_cpu", "none"):
                print("note: %s is a stage-D graph (it has a .dcc); its decode is rtmo_dcc_cpu, not --decode %s" % (onnx_path, a.decode))
        if a.decode == "none":
            # an auxiliary head (--decode none): no corner-net check; aux_heads' TrtBackend is its check
            print(json.dumps(sc, indent=1))
            print("check: skipped (--decode none)")
            return 0
        wh =(shape[3], shape[2]) if shape and len(shape) == 4 else (640, 384)
        try:
            d = check(engine, a.decode, wh)
        except Exception as e:                        # noqa: BLE001
            print(json.dumps(sc, indent=1))
            print("check: FAILED -- %s" % e)
            return 1
        if not dev:                                   # the GPU, as the runtime names it
            sc = write_sidecar(engine, onnx_path, ver, d.get("engine", {}).get("device"), builder, cmd, shape, bench,
                               a.precision, tail)
        print(json.dumps(sc, indent=1))
        print("check: OK", json.dumps(d))
        return 0
    if a.cmd == "sidecar":
        ver, dev = runtime_info()
        sc = write_sidecar(os.path.abspath(a.engine), a.onnx, ver, dev, "by hand", None,
                           onnx_input_shape(a.onnx) if a.onnx else None)
        print(json.dumps(sc, indent=1))
        return 0
    w, h = (int(x) for x in a.input.lower().split("x"))
    try:
        d = check(a.engine, a.decode, (w, h))
    except Exception as e:                            # noqa: BLE001
        print("check: FAILED -- %s" % e)
        return 1
    print("check: OK", json.dumps(d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
