# The main net in C++ (ml_detector_node): no Python on the live detector path

Written 2026-11-09 (branch `wip/mlnet-cpp-2026-11-09`, from `integration/2026-11-08-main-port`). Neel's rule: the live detector path is
C++ / CUDA only. The Python node `learned_detector_node.py` is gone from the launch path (the file stayed as the reference the C++ was held to
until 2026-12-08; it is at the tag `archive/pq2-full-research`).

## What runs

| stage | where | code |
|---|---|---|
| decode the picture, letterbox 960x540 -> 640x384 (warpAffine, border 114) | CPU, ~1 ms laptop | `native/gate_net/learned_driver.cpp` (the board's driver, unchanged) |
| TensorRT engine (float32 I/O; FP16 kernels when the engine is built so) | GPU, own high-priority stream | `native/gate_net/trt_runner.cpp` |
| RTMO head decode (score, NMS, 6 instances) | CPU, 0.01 ms | `native/gate_net/net_decode.cpp` |
| instances -> GateCorners (corner_slots, cand_for) -> v2's pose stage -> judge -> localize filter -> publish gate -> far bound -> `v2+net+` tag -> publish rule -> pose covariance with the net's corner scores | CPU, ~2.4 ms | `native/detector_v2/net_stage.cpp` (`gv2::NetStage`) |
| the node: ROS in/out, the attitude (`--gate-upright level`), SightingArray | CPU | `gate_detector_node.cpp` built with `AIGP_WITH_ML` |

`NetStage` is `gate_net.LearnedStage.observe` with `DET_NET_FALLBACK off`, line for line, on the same C++ cores the Python reached through
bindings (`CornerExtractor::pose_stage`, `Judge`, `V2Publisher`). Refused at start, with a message: `DET_NET_FALLBACK` other than `off`, `DET_NET_TRUST_SIDE_FRAC > 0`,
`DET_NET_STACKED_RIGID`, `DET_NET_AUX_ONBOARD` (GSC is the out-of-frame net in the graph), `DET_NET_GAP_FILL_V2`. The graph's mode
(`ml_gsc`, `runs/detector/ml_main_net.yaml`) uses none of them.

Executables (`ros2_ws/src/aigp_nodes`, built where nvcc's CUDA runtime and TensorRT are, as `gsc_node`; `-DAIGP_TRT_ROOT=DIR` on a laptop):

- `ml_vision_node`: `image_source_node` + the detector in ONE process, intra-process. This is what `detector:=learned` starts, and `ml_gsc` with `ml_gsc_combined:=false`. Between two
  processes the 1.5 MB tap is best-effort DDS traffic and a third to a half of the frames never arrive (`vision_node` exists for the same reason).
- `ml_gsc_node` (2026-11-11; **what `ml_gsc` starts**: `ml_gsc_combined:=true` is the default in every launch file since 2026-11-12):
  the camera, the detector and
  GSC (`gsc_node`'s class) in ONE process: both TensorRT engines on the same frame, the main net's stream at the highest priority and
  GSC's at the lowest, the main net's sightings published when its frame is done, GSC's cascade rule on them in process
  (`docs/architecture/gsc-realtime.md`, "Sixth pass"). `ml_gsc_bench` times it against the serial form.
- `ml_detector_node`: the detector alone, for a graph with the camera elsewhere (it then sees the DDS loss).
- `ml_detector_run`: the same frame offline on a `camera.mkv`, JSON lines; `tools/replay/ml_cpp_rows.py convert` makes the detector parquet the fusion replay takes, `diff` compares two detectors per frame.

Configuration: `tools/ros2/vision_cfg.py` writes the resolved `DET_NET_*` as the bundle's `detector.net` section (and no longer builds a net while it makes a bundle).
Launch: `net_engine:=PATH` (default: `DET_NET_ENGINE` when the backend is trt, else the engine beside the bundle's ONNX chosen by `net_topk`), `net_topk:=K` (since 2026-11-23
the recommended ONNX is itself a top-64 graph, `...l0.top64.dcccpu`, and any other K is refused: `0` and `128` needed the full graph, now
OBSOLETE under `models/learned/obsolete/`; until then the default was 128, `X.top128.engine`), `ml_stats:=FILE` (frames, rows, top-K saturated frames, per-stage ms at exit).
**Top-K is the default** (2026-11-09; the history below is of the K-128 cut of the full graph, superseded 2026-11-23): the same instances as the full graph on every frame of the held-out logs in strict FP32, closer to the FP32 reference than the full graph in FP16,
about a third of its GPU time (docs/architecture/gsc-realtime.md, third pass). Make it once per model: `tools/learned/export/topk_head.py X.onnx X.top128.onnx --k 128` (an
onnx-capable Python), then `onboard/net_engine.py build X.top128.onnx` where it runs. `LearnedFrameDriver` reads K from the engine (an `anchor_idx` (1, K) output, float32; every
output on K rows), so `net_engine:=` takes either kind; a frame whose K rows are all above tau is counted as saturated (it may have lost an anchor; none at K 128 on 0200 / 0135 / 0127).
`ml_detector_run` takes `--net-topk K` the same way.
**The node refuses to start when the engine or its `.engine.json` is missing**, and says how to build it (`onboard/net_engine.py build X.onnx`, an install-time step on the board; Python is a
build tool there, not on the live path). The sidecar's `label_pixel_convention` is read (a missing or unknown one is refused), as `gate_net.label_shift_canvas`. `net_runtime:=ort` is refused.

## Results (2026-11-09, laptop RTX 4090, WSL Ubuntu-22.04, TRT 10.3)

### Per frame against the Python node (same engine, FP32, `ml_detector_run` vs gate_net.LearnedStage)

| log | frames | rows C++ = Python | matched | position delta | method / trust flips |
|---|---|---|---|---|---|
| frodo 0200 | 1972 | 2849 | 2849 | 0.0 m | 0 / 0 |
| gollum 0135 | 2170 | 2565 | 2565 | 0.0 m | 0 / 0 |
| gollum 0127 | 910 | 1025 | 1025 | 0.0 m | 0 / 0 |

Downstream (ml_gsc chain: bd_arms, gsc_replay, anygap, fbmsb): every number is identical to the Python node's, to the last digit.

| log | worst gap | gaps > 0.25 s | wrong / judged | fused median / p90 (m) |
|---|---|---|---|---|
| 0200 | 1.433 s | 5 | 5 / 1962 | 0.0355 / 0.0794 |
| 0135 | 8.330 s (present in every arm) | 4 | 10 / 994 | 0.0414 / 0.0781 |
| 0127 | 0.084 s | 0 | 0 / 222 | 0.0688 / 0.1239 |

FP16 engine (built with `onboard/net_engine.py build`): about 0.6 % of frames differ (max position delta 0.46 / 1.14 / 0.13 m on 0200 / 0135 / 0127), 4 / 8 / 4 fewer rows.
Same worst gaps; wrong rows 5 / 11 / 0 (one more than FP32 on 0135, which misses the strict "sum of wrong <= reference" line by one row); medians and p90 within 0.0006 m. FP16 is usable; FP32 is the exact match.

### Live ROS replay of 0200, `detector:=learned` + GSC (`ml_gsc`)

| setup | detector frames | GSC frames in | worst gap | gaps > 0.25 s | fused med / p90 | wrong |
|---|---|---|---|---|---|---|
| two processes (camera + detector), default DDS | 1281 of 1967 (65 %) | 1227 | 1.400 | 5 | 0.0347 / 0.0769 | 2 / 1464 |
| `ml_vision_node`, default DDS | 1958 (99.5 %) | 488 | 1.600 | 6 | 0.0333 / 0.0817 | 4 / 1808 |
| `ml_vision_node` + `config/fastdds_shm/DEFAULT_FASTRTPS_PROFILES.xml` (now the launch default with GSC) | 1955 of 1964 (99.5 %) | 1964 of 1964 | 1.400 | 5 | 0.0329 / 0.0753 | 4 / 1971 |
| in-process reference | 1972 | - | 1.433 | 5 | 0.0355 / 0.0794 | 5 / 1962 |

The Python node lost about 40 % of its fixes (10 gaps over 0.25 s, 2.10 s worst). The C++ composed node processes 99.5 % of the frames and matches the in-process gap pattern (same 5 gaps over 0.25 s, worst 1.40 s against 1.43 s).
Rows fused 2240 accepted against 2233 in-process; 5 invalid against 4 (one extra comes from a late frame, `out99`).
The remaining gaps are the in-process ones (the 1.4 s gap is a view with no gate fix by any source).

The lesson: a 1.5 MB image over best-effort DDS between two processes is lossy (35 to 75 % lost, depending on the receiver). Camera and detector are therefore one process (intra-process, as `vision_node`), and the shared-memory profile `config/fastdds_shm/DEFAULT_FASTRTPS_PROFILES.xml` takes the picture to `gsc_node`.
`aigp_launch_common.gate_nodes` starts the camera/detector process and `gsc_node` in `config/fastdds_shm/` when GSC is on, where Fast DDS loads `DEFAULT_FASTRTPS_PROFILES.xml` from the working directory (no environment variable; `FASTRTPS_DEFAULT_PROFILES_FILE` until 2026-11-11).

### Latency (one `ml_detector_run`, 400 frames of 0200, GPU otherwise idle; the laptop was shared with other agents, so possibly contended)

| stage | FP32 ms (mean / p95) | FP16 ms (mean / p95) |
|---|---|---|
| letterbox (CPU) | 0.84 / 1.0 | 0.84 / 1.0 |
| TensorRT | 7.8 / 8.8 | 4.8 / 5.8 |
| decode | 0.01 | 0.01 |
| pose + publish (CPU) | 1.44 / 2.2 | 1.40 / 2.1 |
| total | 10.1 / 11.4 | 7.1 / 8.2 |

Inside the live graph (composed node, contended with GSC and fusion, FP32): TensorRT 10.3 ms mean, 13.6 p95; total 13.8 mean, 17.7 p95.

Orin NX prediction (the GSC method of `gsc-realtime.md`: TRT net x15, pessimistic x25; CPU x2.3, pessimistic x3): FP16 TRT about 72 ms (pessimistic 120 ms), CPU about 5 ms (7 ms), total about 77 ms (pessimistic 127 ms), i.e. 13 fps (8 fps). This is NOT 30 fps: the net would run on every second or third frame on the board unless it gets INT8 or a smaller input. Needs the board to confirm; none was available. The Orin needs its FP16 engine built on the device.

### Not ported (refused at start with a message)
`DET_NET_FALLBACK` other than off, `DET_NET_TRUST_SIDE_FRAC` > 0, stacked-rigid, aux-onboard, gap-fill-v2. The `ml_gsc` graph uses none.
Untested here: the aarch64 build (no board, no cross toolchain; the new library has no `.cu` files, so it needs nothing beyond what `gsc_node` already needs), the engine's sha256 is not checked in C++.
