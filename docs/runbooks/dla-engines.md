# DLA engines on the Orin NX (main net on DLA0, GSC on DLA1)

!!! note "Study record (2026-12-06)"
    A study record, not a deployed path. The FP16 GSC engine below is OBSOLETE: GSC runs qb INT8 everywhere
    (`gsc_e2l_640x384.qb_int8`, Neel 2026-11-17; [Get the models](get-the-models.md)).

    The tools its commands run (`tools/learned/export/dla_*.py`, `tools/amodal_corners/gsc/rt/`) were removed on 2026-12-08.
    They are at the tag `archive/pq2-full-research`, and every command below needs a tree at that tag.

Status: recipe only. Nothing here has been run on a board yet. The laptop part (steps 1-2) has been run and checked.
The board's `trtexec --verbose` log decides what really lands on the DLA. `dla_coverage.py` only applies the documented rules.

## 1. Make the DLA-ready ONNX (laptop, WSL)

```bash
cd <repo-root>
PY=~/miniconda3/envs/rtmo_export/bin/python
M=models/learned/obsolete/sim90_exposure_wide_epoch_1_head_only.top128   # the previous main net (OBSOLETE since 2026-11-23); this runbook is the record of the DLA study
$PY -s tools/learned/export/dla_ready.py $M.i8a.onnx $M.i8a.dla.onnx       # main net, INT8 Q/DQ graph
$PY -s tools/learned/export/dla_ready.py $M.onnx     $M.dla.onnx           # main net, FP16 graph
$PY -s tools/learned/export/dla_ready.py ~/gscrt/eng/gsc_e2l_640x384.onnx ~/gscrt/dla/gsc_e2l_640x384.dla.onnx
#   optional, GSC only: --dense-dilated -> gsc_e2l_640x384.dla_dense.onnx (see section 5)
```

There are two exact rewrites, and each sidecar `.onnx.json` is copied with a `dla_ready` note:

- The SPP max pools 9 and 13 become chains of 5x5 pools (the SPPF identity).
- The shape-only subgraphs (Shape, Slice, Concat and the rest) are folded to constants, and Resize sizes become integer scales.

## 2. Check equivalence (laptop)

```bash
# TensorRT from the pip wheels: each `cmp ... --trt` below takes --trt-root /opt/trt103 (no PYTHONPATH / LD_LIBRARY_PATH)
$PY -s tools/learned/export/dla_ready_check.py pools
$PY -s tools/learned/export/dla_ready_check.py cmp $M.i8a.onnx $M.i8a.dla.onnx --calib ~/gscrt/i8/calib.npz --trt --trt-root /opt/trt103 --precs int8
$PY -s tools/learned/export/dla_ready_check.py cmp $M.onnx $M.dla.onnx --calib ~/gscrt/i8/calib.npz --trt --trt-root /opt/trt103 --precs fp32s,fp16
$PY -s tools/learned/export/dla_ready_check.py cmp ~/gscrt/eng/gsc_e2l_640x384.onnx ~/gscrt/dla/gsc_e2l_640x384.dla.onnx \
    --calib ~/gscrt/g8/calib.npz --trt --trt-root /opt/trt103 --precs fp32s,fp16
$PY -s tools/learned/export/dla_coverage.py $M.i8a.dla.onnx --int8 --only /backbone/ /neck/
```

Do not go to the board unless each `cmp` prints PASS. The two TensorRT engines in each comparison share one timing cache, so
identical layers get identical tactics. Measured 2026-11-09 on the laptop (RTX 4090, TensorRT 10.3, 20 canvases):

- onnxruntime FP32: bit-identical on all three graphs.
- TensorRT strict FP32: bit-identical for GSC and the main net.
- GSC FP16: bit-identical.
- Main net FP16: inside TensorRT's own build-to-build spread.
- Main net i8a INT8: identical except kpts, max 1.5 px, much less than its rebuild spread.

Without a shared cache, two builds of the same ONNX already differ by up to about 1e-4 in FP32, so that check would compare
tactic noise, not the rewrite.

## 3. Build on the Orin NX (JetPack 6.2, TensorRT 10.3)

Copy the `.dla.onnx` files and their `.json` sidecars to `~/models/learned/` on the board. Build there. Never copy an engine.
`T=/usr/src/tensorrt/bin/trtexec`.

**Main net, INT8 + FP16, backbone and neck on DLA0.** The head, decode and top-K stay on the GPU. The attention encoder
(`/neck/encoder.0/...`) also stays on the GPU: only its Softmax is DLA-able, and alone on the DLA it would cost two more hand-offs.
`--layerDeviceTypes` exists in TensorRT 10.3's trtexec. Its form is `name:GPU|DLA,...`, read left to right, and a later entry
overrides an earlier one. `dla_device_spec.py` writes the spec from TensorRT's own parse of the ONNX, so the layer names are the
engine's. It pins every compute layer outside the prefixes to the GPU and leaves Constant, Shape and Q/DQ unpinned. Copy it to
the board beside `net_engine.py`. It needs only the `tensorrt` Python module that JetPack ships.

```bash
python3 tools/learned/export/dla_device_spec.py ~/models/learned/X.top128.i8a.dla.onnx \
    --dla /backbone/ /neck/ --gpu /neck/encoder/ > ~/models/learned/main_dla0.spec
$T --onnx=$HOME/models/learned/X.top128.i8a.dla.onnx --saveEngine=$HOME/models/learned/X.top128.i8a.dla0.engine \
   --useDLACore=0 --allowGPUFallback --int8 --fp16 "--layerDeviceTypes=$(cat ~/models/learned/main_dla0.spec)" \
   --timingCacheFile=$HOME/models/learned/timing.cache --profilingVerbosity=detailed \
   --verbose --dumpLayerInfo --exportLayerInfo=$HOME/models/learned/main_dla0.layers.json \
   --dumpProfile --separateProfileRun --useCudaGraph --duration=10 > ~/models/learned/main_dla0.build.log 2>&1
python3 ~/target/net_engine.py sidecar ~/models/learned/X.top128.i8a.dla0.engine --onnx ~/models/learned/X.top128.i8a.dla.onnx
python3 ~/target/net_engine.py check ~/models/learned/X.top128.i8a.dla0.engine
```

If the spec is not accepted, there is a Python alternative. It uses the same placement, built with
`IBuilderConfig.set_device_type`, and on the board it prints the engine's layer list:
`python3 tools/learned/export/dla_device_spec.py X.top128.i8a.dla.onnx --dla /backbone/ /neck/ --gpu /neck/encoder/ --build X.top128.i8a.dla0.engine --core 0 --precision int8`

**GSC E2 L, FP16, everything on DLA1** (OBSOLETE model: GSC is qb INT8 everywhere since 2026-11-17). The GPU keeps only what cannot run on the DLA.

```bash
$T --onnx=$HOME/gscrt/dla/gsc_e2l_640x384.dla.onnx --saveEngine=$HOME/gscrt/dla/gsc_e2l_640x384.dla1.fp16.engine \
   --useDLACore=1 --allowGPUFallback --fp16 --timingCacheFile=$HOME/gscrt/dla/timing.cache --profilingVerbosity=detailed \
   --verbose --dumpLayerInfo --dumpProfile --separateProfileRun --duration=10 > ~/gscrt/dla/gsc_dla1.build.log 2>&1
```

## 4. Read the placement and timings

- **Placement:** search the `--verbose` build log for `Layers Running on DLA` and `Layers Running on GPU`. Each `{ForeignNode[...]}`
  on the DLA list is one DLA subgraph, i.e. one loadable; at most 16 are allowed per core. Count them:
  `grep -c "ForeignNode" main_dla0.build.log` (`grep -A200 "Layers Running on DLA"` gives the list). The target is the
  laptop prediction in section 6. `Validation failed for DLA layer` or `DLA compiler failed` names a layer that fell back.
- **Timings:** `--dumpProfile --separateProfileRun` prints per-layer times without slowing the benchmark run. Read the summary's
  GPU compute time and the throughput. A DLA loadable shows up as one `{ForeignNode}` row.
- **While it runs:** `sudo tegrastats --interval 200 | tee tegra.log` in a second shell. Watch `GR3D_FREQ` (GPU load), DLA0 and DLA1
  activity (shown as `NVDLA0` / `NVDLA1` on JetPack 6), `EMC_FREQ` and VDD_IN at the 25 W power mode. Run main and GSC together
  (two trtexec runs at the same time, `--loadEngine=`) to see how they contend.

INT8 on the DLA is not verified. NVIDIA's DLA notes say that Q/DQ placed for the GPU (`int8_qdq.py` puts Q/DQ on conv inputs only)
can leave layers in FP16 on the DLA or force reformats. If the build log shows that, or the INT8 DLA engine fails the bar, rebuild
DLA0 with `--fp16` only from `$M.dla.onnx` and compare.

## 5. Plug the engines into the nodes

- **Main net:** `net_engine:=/home/<user>/models/learned/X.top128.i8a.dla0.engine`, a launch argument
  (`aigp_launch_common.py`) passed to `ml_detector_node`. Offline, use `ml_detector_run ... --net-engine E`.
  The engine needs its `.engine.json` sidecar (`net_engine.py sidecar`).
- **GSC:** use `gsc_engine:=/home/<user>/gscrt/dla/gsc_e2l_640x384.dla1.fp16.engine` (a launch argument, gsc_node parameter
  `gsc_engine`). Alternatively `gsc_onnx:=` can point straight at the engine file. Without `gsc_engine`, gsc_node uses or builds
  `<onnx>.fp16.engine` beside the ONNX, and that engine is a GPU engine.
- **Check the core:** the C++ runtimes (`native/gsc/net`, the main net's) do not call `IRuntime::setDLACore`. Before trusting
  that main runs on DLA0 and GSC on DLA1, check tegrastats during a replay. If both land on one core, the runtime needs a
  `setDLACore` call. That is a code change and needs its own review.
- **Dilated conv:** if the board log puts `/net/b8/b8.2/dw/dw.0/Conv` (3x3, dilation 4, pad 4) on the GPU, rebuild GSC from the
  `--dense-dilated` ONNX. That ONNX has the same conv as a dense 9x9 kernel of zeros: exact, and onnxruntime gives identical output.

## 6. Laptop prediction (dla_coverage.py, the documented TensorRT 10 rules)

| graph | DLA subgraphs | hand-offs (G->D, D->G, input) |
|---|---|---|
| main top128 i8a (and FP16), `--only /backbone/ /neck/`: before | 2 | 4, 5, 1 |
| after dla_ready | 2 | 2, 4, 1 |
| before, with the encoder on the GPU too (the spec above) | 1 | 3, 4, 1 |
| after, with the encoder on the GPU too (the spec above) | 1 | 1, 3, 1 |
| GSC E2 L: before | 4 | 7, 9, 1 |
| after dla_ready | 1 | 2, 2, 1 |
| after, with --dense-dilated | 1 | 1, 1, 1 |

What stays on the GPU in GSC is the global context branch: ReduceMean over 12x20, then Gemm, SiLU and two Unsqueezes. That makes
one round trip.

## 7. The bar

An engine that changes the published rows must pass the GSC real-time bar, `tools/amodal_corners/gsc/rt/ACCEPTANCE.md`. Lines 1-4:
worst gap, fused error, wrong rows and GSC valid fixes. The held-out logs are frodo_0200_auto, gollum_0135_auto and
gollum_0127_auto. Never use 0185 here.

1. **GSC engine:** on the board, for each held-out log, run
   `python3 -s tools/amodal_corners/gsc/rt/run_chain.py ~/gscrt/g/<log> PUB/<log>.jsonl --fast --video <log>/camera.mkv --engine gsc_e2l_640x384.dla1.fp16.engine`.
   Copy `PUB/` to the laptop.
2. **Main engine:** run `ml_detector_run --net-engine X.top128.i8a.dla0.engine` on each log's camera.mkv. Then
   `tools/replay/ml_cpp_rows.py convert RUN.jsonl REF.parquet OUTDIR`.
3. **Score on the laptop:**
   `bash tools/amodal_corners/gsc/rt/score_modes.sh PUB OUT [--ml-dir OUTDIR]`. For the main-net change, use the CPU
   reference pub `~/anygap/real/in/pub` as PUB together with `--ml-dir`.
4. **Compare:** `python3 tools/amodal_corners/gsc/rt/score_compare.py BASE/summary.json OUT/summary.json`. Lines 1-4 must hold
   for both modes (v3gsc and mlgsc). BASE is the CPU chain, or the GPU FP16 engine that is already accepted.
