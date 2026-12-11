# Get the models (fresh clone to a running ml_gsc)

!!! success "You need exactly two models"
    **ML main net** `sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu` (recommended since 2026-11-23) and **GSC** `gsc_e2l_640x384.qb_int8` (E2 L, INT8; since 2026-11-17; its weights g04 since 2026-12-08, sha256 `0768637d87a1`). Both ONNX models live in-repo under `ml_detector_models/`; optional probe/timing `*.mkv` clips are published as release assets. Only these two models sit at `models/learned/` top level. **Everything under `models/learned/obsolete/` (local) is not for use** (the previous main net `sim90_exposure_wide_epoch_1_head_only.top64.onnx`
    and its full graph `sim90_exposure_wide_epoch_1_head_only.onnx`, the FP16
    `gsc_e2l_640x384.onnx`, the rejected Q2bA net, and GSC's previous qb INT8 weights `c1117ab4e256`). The README's Models table says the same.

`models/` is not in git, but the repo carries the ONNX weights and sidecars in `ml_detector_models/` (without the large `*.mkv` videos).
**The usual path: `bash tools/fetch_models.sh`** (no argument: it installs from `ml_detector_models/` offline), then
rebuild the engines in the pre-flight step (section 4; engines do not rebuild by themselves: launch only warns when an engine was built from a
different ONNX). For the optional probe and timing videos (`*.mkv`), pass `--url https://github.com/AIofSauron/sulimo/releases/download/assets-v1` (or `--from DIR` on a folder you downloaded); the in-repo install skips `*.mkv` clips with a note. The script checks every file's size and sha256 against `tools/models_manifests/models-2026-12-08.txt` (in git) and installs them under `models/`. The push sends the laptop's `models/`; without it no model reaches the board.

## What is in CURRENT_USE_THESE

| Folder / file | Installed at | Used by |
|---|---|---|
| `ml_main_net/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx` + `.onnx.json` + `.onnx.dcc` (27.2 MB + 1.4 MB) | `models/learned/` | **the ML main net** (`ml_gsc`; since 2026-11-23, sha256 `80f0ac0cf918`): the deployed sim90_exposure_wide epoch 1 weights rewritten exactly (L0), top-64, the DCC on the CPU (decode `rtmo_dcc_cpu`, weights in the `.dcc`); named by `runs/detector/ml_main_net.yaml`; the input of the engine build in step 4 |
| `gsc/gsc_e2l_640x384.qb_int8.onnx` + `.json` (4.2 MB) | `models/learned/` | **GSC, the default in every form** (Neel 2026-11-17): E2 L's INT8 QAT; since 2026-12-08 the g04 weights (sha256 `0768637d87a1`; the previous `c1117ab4e256` is OBSOLETE). Rebuild the engine after installing them (step 4) |
| `support_not_models/probe_clip.mkv` (17.8 MB) + `.pose.csv` | `models/probe/` | not a model: the startup self-check's clip |
| `support_not_models/day_one_0200.{flight.aigplog,camera.mkv,meta.json}` | `models/probe/day_one_0200/` | not a model: the 30 s replay excerpt of `tools/preflight_day_one.py` |
| `support_not_models/timing_0185_stack.mkv`, `timing_0185_dense.mkv`, `timing_0200_dense.mkv` (about 37 MB each) + `.pose.csv` | `models/probe/` | not a model: the real clips `tools/time_detector.py` times the detectors on (`tools/replay/timing_clips.yaml`; manifest `models-2026-12-06`, unchanged in `models-2026-12-08`). **TIMING ONLY**: cut from 0185 and 0200 with Neel's word (2026-12-06); never fit, tune or score on them |

`v3` needs none of these. **Engines are not on the Drive**: a TensorRT engine belongs to one TensorRT version and one GPU, so each
machine builds its own (step 4).

## 1. Get the files

**From the repo (default):** nothing to download; go to step 2 and run `bash tools/fetch_models.sh` with no argument.

**Optional probe/timing clips (`.mkv`):** download directly over HTTPS with `--url` (step 2) or download the release archive in a browser and pass `--from DIR`.

## 2. Check and install

```bash
# Default: install the two models from in-repo ml_detector_models/ (offline)
bash tools/fetch_models.sh

# Or fetch everything (including optional probe/timing *.mkv videos from GitHub Releases):
bash tools/fetch_models.sh --url https://github.com/AIofSauron/sulimo/releases/download/assets-v1
# Or from a local folder downloaded in a browser:
bash tools/fetch_models.sh --from ~/Downloads/sulimo-assets

# Verify every installed file against the manifest:
bash tools/fetch_models.sh --verify-only
```

Every file is checked before any is installed; a mismatch installs nothing. Run it again any time: files already there with the
right sha256 are left alone.

## 3. Build

```bash
ros2_ws/build.sh                                                     # Jetson: JetPack's TensorRT is found automatically
ros2_ws/build.sh --base ~/aigp_ros2 -DAIGP_TRT_ROOT=/opt/trt103      # laptop/WSL: the TensorRT dir (DIR/include, DIR/tensorrt_libs)
```

Clone and build in a path with no spaces. On WSL keep the build on the Linux filesystem (`--base`). Without CUDA or TensorRT the configure
**fails** (`AIGP_GPU_NODES` is ON by default: it never builds a graph without `gsc_node`, the ML nodes and `mode_probe` unasked).

The launch makes its configuration bundle with `tools/ros2/bundle.py`, which imports the estimator, sequencer, control, logging,
fc_link and detector C++ modules once per clone (about 6 minutes in all; without them the launch stops with
`No module named '_eskf15_native'` or similar):

```bash
for m in eskf sequencer control logging fc_link detector detector_v2; do native/build.sh $m; done
```

## 4. Build the engines (once per machine)

GSC's engine (qb INT8, the default in every form; `gsc_e2l_640x384.qb_int8.int8.engine`): build it before the first launch, on every
machine (the drone launch refuses to start with either engine missing and prints the build command; on a Jetson the command in
[Deploy and fly](deploy-and-fly.md) section 1b, with the board's `trtexec`). On a laptop whose TensorRT is the pip layout:

```bash
python3 onboard/net_engine.py --trt-root /opt/trt103 build models/learned/gsc_e2l_640x384.qb_int8.onnx --out models/learned/gsc_e2l_640x384.qb_int8.int8.engine --builder python --precision int8 --decode none
```

(its closing `check: FAILED` line is harmless here too; about 1 minute).

!!! danger "GSC's weights changed on 2026-12-08 (g04): rebuild its engine"
    The file name is the same, and `gsc_node` loads an existing `gsc_e2l_640x384.qb_int8.int8.engine` (since 2026-12-08 with a launch WARNING naming both sha256s when its sidecar records another ONNX) whichever ONNX it
    was built from. On a machine that built the engine before 2026-12-08, delete `models/learned/gsc_e2l_640x384.qb_int8.int8.engine`
    and its `.json`, then build it again (the command above; on a Jetson, [Deploy and fly](deploy-and-fly.md) section 1b). Its
    sidecar's `onnx_sha256` must be `0768637d87a16a0ff74a1cc3192aba6c1266560fcadd533d86fcd82d40de92ad`.

The **main net's engine is not built by the launch**: `ml_detector_node` refuses to start without it. Build it from the ONNX:

```bash
python3 onboard/net_engine.py build models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx --decode rtmo_dcc_cpu                    # Jetson (trtexec)
python3 onboard/net_engine.py --trt-root /opt/trt103 build models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx --decode rtmo_dcc_cpu --builder python   # laptop
```

It writes `sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.engine`, `.engine.json` and `.engine.dcc` (the DCC's weights, copied from the ONNX's `.dcc`) beside the ONNX (about 4
minutes on a laptop GPU). The engine's sidecar says `decoder: rtmo_dcc_cpu`, which selects the C++ decode that runs the DCC on the CPU for
the NMS survivors (on `net_dcc_threads` threads, a node parameter in the bundle, default 3); the launch record shows the engine, its
decoder and the `.dcc` (`model.main_net_engine`, `model.main_net_decoder`, `model.main_net_dcc`). The ONNX is a top-64 graph, so
`net_topk` is 64 (the default); `net_topk:=0` / `128` needed the obsolete full graph and are refused. Its last line,
`check: FAILED -- ... _gate_net_native is not built`, is harmless: that check belongs to the old Python net path, and the engine and
its sidecar are already written. On a laptop `--trt-root /opt/trt103` (an option of the tool, before `build`) loads TensorRT's
pip wheels from that directory: no `PYTHONPATH` or `LD_LIBRARY_PATH` (no environment variable is read or set anywhere in the
repository). The launched nodes find TensorRT through their rpath and need nothing in the shell.

## 5. Run

```bash
source ros2_ws/install/setup.bash        # or <base>/install/setup.bash
ros2 launch aigp_nodes drone.launch.py detector_mode:=ml_gsc args:="--drone gollum --profile course"   # main net + GSC; self-check first (course_0185: the ANGLE fallback)
ros2 launch aigp_nodes drone.launch.py detector_mode:=v3_gsc args:="..."    # the C++ detector + GSC (no main net)
ros2 launch aigp_nodes drone.launch.py detector_mode:=v3 args:="..."        # the C++ detector alone
# each is a DRY RUN (props off: the throttle never leaves idle) unless fly:=true is typed
```

`gazebo.launch.py` and `replay.launch.py` take the same `detector_mode:=` ([the full stack in the simulator](sim-full-stack.md),
[the self-check](mode-probe.md)). The self-check is advisory: it warns and `ml_gsc` runs anyway; `probe:=false` skips it.

## Troubleshooting

- `SHA256 ... does not match`: the download is damaged (browser zips can truncate large files); download that file again.
- `ml_detector: the main net's engine ... is not there`: step 4.
- `No module named '_..._native'` from the launch: step 3's `native/build.sh` line.

## GSC's net: qb INT8 is the default, E2 L FP16 is OBSOLETE (Neel 2026-11-17)

GSC runs on `gsc_e2l_640x384.qb_int8.onnx` in every form: `ml_gsc` as one process and as two (`ml_gsc_combined:=false`) and `v3_gsc`
(Neel 2026-11-12: INT8 GSC accepted as nearly equivalent; bar lines 1-3 pass, line 4 three valid ml_gsc rows short, 0185 equal to E2 L
FP16; 2.87 against 3.69 ms at 8 SMs. Neel 2026-11-17: qb is the default everywhere). One constant pair serves every form,
`GSC_DEFAULT_ONNX` / `GSC_DEFAULT_ENGINE` in `aigp_launch_common.py`. `gsc_e2l_640x384.onnx` (FP16) is **OBSOLETE**: selecting it
with `gsc_onnx:=` / `gsc_engine:=` still works for a comparison, but the launch and `gsc_node` print
`OBSOLETE GSC model: gsc_e2l_640x384 FP16, superseded by qb INT8 (Neel 2026-11-17)` and the bundle's `launch_settings` entries for the
files, and `ml_gsc_form`, carry `obsolete: true`. The files stay in `models/learned/` (and in the manifests) and are never deleted.
`gsc_onnx:=` / `gsc_engine:=` win in every form; `ml_gsc_form` records the files. Build the engine as in step 4.

The manifest `models-2026-12-08` (the current one; `models-2026-12-06` before) lists it, and the Drive folder `models/CURRENT_USE_THESE/gsc/` holds it.

## Rejected models (Neel 2026-11-17)

**Q2bA, the cut-down ML main net, is rejected and must not reach `main`.** It failed its bar against the deployed net
(`sim90_exposure_wide_epoch_1_head_only.top64`, the main net then; since 2026-11-23 its exact rewrite `sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu`):

| | Q2bA | deployed |
|---|---|---|
| 0185 accurate frames | 1101 (272 lost) | 1368 |
| sim accurate frames | 1013 | 1057 |
| val AP | 0.895 | 0.917 |

`REJECTED_MODELS` in `onboard/seqlib/launch_record.py` maps the sha256 of its `q2_top64.onnx`, `q2_top64.fp16.engine`, `best.pt` and
`last.pt` to the reason. A launch whose main-net engine, sidecar or GSC files hash to one of them refuses to start (at startup only,
never mid-flight), and `tools/test_rejected_models.py` (in the unit suite) fails if a tracked `*.onnx` / `*.engine` / `*.pt` /
`*.pth` / `*.plan` file has one. `models/` and the model extensions under `tools/learned/` are in `.gitignore`. The code that was
under `tools/learned/q2/` is at the tag `archive/pq2-full-research`.

## The main net of 2026-11-23 (Neel: "If it's the same but faster, then do that")

`sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu` is the previous main net (`sim90_exposure_wide_epoch_1_head_only.top64`) with its weights unchanged, written exactly as
"L0" (`docs/architecture/light-mainnet-design.md`), and the RTMO head's DCC taken out of the TensorRT graph and run in the C++ decode on the
CPU for the at most 6 NMS survivors ("stage D"). FP32 parity: corners within 7.3e-4 px. Bar logs (mlgsc invalid / wrong / valid): 13 / 15 /
304 against the previous engine's 12 / 14 / 301, inside the FP16 rebuild spread (297-304). 0185 (read-only, location gain): 1370 accurate /
209 wrong against 1368 / 207. Main net at 8 SMs: 4.18 -> 2.80 ms. The previous files are in `OBSOLETE_DO_NOT_USE/2026-11-23_main_net/` on
the Drive and, on a machine that had them, `models/learned/obsolete/`.
