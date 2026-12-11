# The learned detector on the drone

!!! warning "Archived: the Python path of 2026-10-13"
    This page describes the Python learned-detector path as it stood on 2026-10-13, kept as the record; its body is not updated.
    Its commands use the Python launcher `./run`, which was removed on 2026-12-08: none of them runs today.
    The live path is the C++ `ml_gsc_node` (the camera, the main net and GSC in one process, TensorRT): [The main net in C++](../architecture/mlnet-realtime.md),
    [Use GSC](../runbooks/use-gsc.md). In `ml_gsc` the net's fallback to the classical detector is off (`DET_NET_FALLBACK off`; the C++ refuses any other value).

`--gate-detector learned`: a corner network (RTMO or YOLOv8-Pose, head-only graph) finds the gates'
eight corners on the 960x540 tap, v2's pose, verdict and publish chain turns them into sightings, and
`map_fusion` and the ESKF take them unchanged. On a frame where the net publishes nothing, the
classical V3 runs instead.

Where the weights come from (they are not in git): [get the models](../runbooks/get-the-models.md).

**State on 2026-10-13.** Built and checked on the laptop (Python reference and C++/TensorRT, both
replayed end to end on Gollum 0185). **Nothing here has run on a drone.** Every step that needs the
drone on the cable is a checklist item in section 9, not a claim.

| Where | What runs | Status |
|---|---|---|
| Laptop, Python | `flight_client/gate_net.py`, `DET_NET_BACKEND ort` (onnxruntime, CPU) | Works. Replay of 0185 complete. It is the reference: about 300 ms a frame, never for flight |
| Laptop, C++ | `_gate_net_native` (TensorRT 10.3 in WSL from pip wheels), `DET_NET_BACKEND trt` | Works. Matches the reference (section 7). Replay of 0185 complete |
| Board (Orin NX, JetPack 6.2, TensorRT 10.3) | the same C++, built by `native/build.sh` on the board | **Untested.** Not built, no engine, no self-test, no flight |

## 1. How it fits together

```
camera -> 960x540 tap (BGR) --+--> letterbox to 640x384 (s = 2/3, pad_y 12, border 114)
                               |      -> engine (FP16 TensorRT on the board; ONNX on onnxruntime as the reference)
                               |      -> decode: score > DET_NET_SCORE_MIN, top-k, NMS, at most DET_NET_MAX_INST
                               |      -> 8 corners per gate in tap px: x = 1.5 x640, y = 1.5 (y640 - 12)
                               |      -> corners with kpt score >= DET_NET_CORNER_CONF, inside the tap
                               |      -> v2's pose (leave-one-out PnP), judge_all, localize filter,
                               |         DET_VERIFIED_ONLY, the far bound and the caps (V2Publisher)
                               |      -> sightings, method 'v2+net+...'
                               +--> fallback (DET_NET_FALLBACK): the classical V1pV2 with V3's params
                                      -> sightings, its own methods
          sightings -> map_fusion -> ESKF        (unchanged)
          one `netdet` record per frame -> the log
```

Code:

| File | What |
|---|---|
| `flight_client/gate_net.py` | The reference and the mode. Letterbox and its inverse. Decoders (`rtmo_head`, `yolo_head`, `rtmo_ort`). Backends (`ort`, `trt`). Fallbacks (`off`, `no_instances`, `no_publish`). `LearnedStage`, the sha and sidecar checks, the PREFLIGHT self-test CLI. Each set is a registry: an unknown name raises when the stage is built |
| `flight_client/gate_detector.py` | `learned` in `GATE_DETECTOR_MODES`. `observe_all`'s learned branch. `make_net_publisher`. The V1pV2 branch moved verbatim into `_observe_all_v1pv2`; the 0185 regression check is bit-identical across that move |
| `native/gate_net/` | `LearnedFrameDriver`: CPU letterbox (the same `warpAffine`), TensorRT 10 `enqueueV3` on its own CUDA stream with pinned buffers, the decode line for line. Bound by pybind as `_gate_net_native`; the GIL is released during `infer` |
| `onboard/net_engine.py` | Builds the engine where it runs (trtexec, or the Python builder). Writes the sidecar and runs the check |
| `onboard/netdet_report.py` | The `netdet` topic summarised: fallback share, `net_ms`, `pose_ms`, `fallback_ms`, `frame_ms` |
| `tools/learned/deploy/deploy_net.sh` | Sections 2 to 4 from the laptop over ssh |
| `tools/learned/export/export_rtmo_head_only.py` | An RTMO checkpoint to the head-only ONNX, checked against the eager model |
| `runs/archive/learned.yaml` | The board's run config: `trt`, the engine, V3's params for the fallback |
| `runs/candidates/learned_replay_{ort,trt}.yaml` | The laptop replays' run configs |

`--gate-detector learned` needs `--gate-map` and `--native detector` or `both`. Its pose is v2's step 4 in
C++, so `--native off` is refused at parse time.

## 2. Parameters (`flight_client/params.yaml`, section `gate_net.py`)

| Key | Default | Meaning |
|---|---|---|
| `DET_NET_ENGINE` | null | The model: `.engine` (trt) or `.onnx` (ort). A relative path is from the repo root (on the board, `~`) |
| `DET_NET_ENGINE_SHA256` | null | If set, the file must hash to it. The sidecar's `sha256` is always checked |
| `DET_NET_BACKEND` | `ort` | `trt` (`_gate_net_native`) or `ort` (onnxruntime) |
| `DET_NET_DECODE` | `rtmo_head` | `rtmo_head` (1200 priors at 640x384), `yolo_head` (5040), `rtmo_ort` (mmdeploy's graph with NMS inside; ort only). A decoder whose priors are not the graph's is refused at construction |
| `DET_NET_INPUT_W` / `_H` | 640 / 384 | Must equal the graph's input |
| `DET_NET_SCORE_MIN` | 0.4 | Instance score bar (strictly greater) |
| `DET_NET_NMS_IOU` | 0.65 | NMS IoU |
| `DET_NET_MAX_INST` | 6 | Instances kept per frame |
| `DET_NET_CORNER_CONF` | 0.3 | A corner counts if its score is at least this |
| `DET_NET_FALLBACK` | `no_publish` | When the classical runs: `no_publish` (the net published nothing on this frame), `no_instances` (the net found nothing), `off`, `merge` (the classical cascade on every frame, the net's sightings merged into it per blob by V1pV2's rule; added 2026-10-18), `gap` (the classical cascade on every frame, every net sighting kept, a classical row added only on a blob where the net has no ranged sighting; added 2026-10-18) |
| `DET_NET_REQUIRE_GATE` | false | True: a net sighting whose verdict is not `gate` is withheld, instead of going out bearing-only (2026-10-18, run 0185) |
| `DET_NET_BEARING_MIN_SCORE` | 0.0 | A bearing-only net sighting needs at least this instance score (0: no bar) |
| `DET_NET_TRUST_SIDE_FRAC` | 0.0 | Above 0: the net's pose-trust bar is max(4 px, this x the outer side) instead of the fixed 4 px |
| `DET_NET_LAT_P99_MS` | 10.0 | PREFLIGHT's bar on the self-test's tap-to-corners p99 |
| `DET_NET_SELFTEST_N` | 200 | Timed inferences in the self-test |
| `DET_NET_ORT_THREADS` | 4 | onnxruntime threads |

## 3. Build the engine on the Orin

An engine is specific to one TensorRT version and one GPU. Build it **on the board** from the ONNX.
Never copy one from a laptop.

```
# laptop: push the tree (native/build.sh on the board builds _gate_net_native where TensorRT is)
./sync-drone.sh gollum push
tools/learned/deploy/deploy_net.sh gollum models/learned/rtmo_i8e16_head_640x384_op17.onnx
```

`deploy_net.sh` checks that `_gate_net_native` imports on the board. It copies the ONNX to
`~/models/learned/` and checks the sha256 on arrival. It then runs, on the board:

```
python3 ~/target/net_engine.py build ~/models/learned/rtmo_i8e16_head_640x384_op17.onnx --decode rtmo_head
```

This runs `/usr/src/tensorrt/bin/trtexec --fp16 --timingCacheFile=~/models/learned/timing.cache
--useCudaGraph` and writes:

- `rtmo_..._op17.engine`;
- its sidecar `rtmo_..._op17.engine.json`: sha256, the ONNX and its sha256, `trt_version`, device,
  precision, builder, input shape, the command, and trtexec's own latency of the bare engine;
- the build log.

It then runs `net_engine.py check`: sidecar sha, TensorRT version, deserialisation, and tensor shapes
against the decoder. The timing cache makes the next build of the same graph quicker.

The YOLO graph is the same with `--decode yolo_head`. `--fp32-tail` keeps the decode arithmetic after
the last convolution in FP32. It is off by default; see section 7 for what it buys.

Afterwards, put `DET_NET_ENGINE_SHA256` (printed by `deploy_net.sh`) into `runs/archive/learned.yaml`
if you want the sha pinned, then push again.

## 4. PREFLIGHT

With `learned`, PREFLIGHT has a **hard** check, `learned detector`. It runs
`flight_client/gate_net.py selftest` in a subprocess with the worker's own parameter layers. The check
refuses the run if any of these fail:

- the engine file exists;
- its sha matches the sidecar (and `DET_NET_ENGINE_SHA256` if set);
- it deserialises, and its TensorRT version is the one loaded;
- the tensor shapes match `DET_NET_DECODE` and the input size;
- the fallback name is known;
- the C++ v2 module loads (the pose), and `DET_CORNERS_V2` is on in the worker's parameters;
- 200 inferences from tap to corners, on a fixed noise frame after 5 warm-up runs, have a p99 at or
  under `DET_NET_LAT_P99_MS`.

These are every refusal the detector worker's own build of the stage makes. That build happens on the
worker's first frame, after the arm, where a refusal would only show as an `error` on every frame.

The check's line, in `events.txt`; the console shows it only if it fails, under `--console problems`:

```
learned detector  PASS  rtmo_..._op17.engine sha 1a2b3c4d, TensorRT 10.3.0, rtmo_head at [640, 384]: tap -> corners p50 x / p99 y ms over 200 (bar 10)
```

The same check by hand, on the board:

```
python3 ~/flight_client/gate_net.py selftest --run-config ~/runs/archive/learned.yaml    # exit 0 = pass
```

**The pad smoke inference is a WARNING, never a refusal.** The gate source only starts after the arm,
so PREFLIGHT cannot see a frame. Once the worker has made its first 60 learned frames on the pad (gate 1
in view), the board logs one event:

- `learned_pad OK: last 60 frames: an instance on N, the net published on N, fallback on N, best score S, net X ms median`; or
- `warn learned pad smoke: ...` when the net saw nothing.

On the 0185 replay it read: instances on 60 of 60, published on 60, no fallback, best score 0.96.

## 5. TensorRT on a laptop (WSL Ubuntu 22.04), for development only

The board needs none of this. On the laptop, JetPack's TensorRT version (10.3.0) comes from pip wheels.
Nothing in the system directories changes.

```
# as root, into /opt/trt103 (one directory, deletable); what was done on this laptop, give or take
# the exact wheel names pip resolves
pip download --no-deps tensorrt-cu12-libs==10.3.0 tensorrt-cu12-bindings==10.3.0 \
    nvidia-cuda-runtime-cu12==12.6.77 nvidia-cuda-nvcc-cu12==12.6.*
pip install --no-deps --target /opt/trt103 <the wheels>
ln -s tensorrt_bindings /opt/trt103/tensorrt
# the TensorRT v10.3.0 headers (github.com/NVIDIA/TensorRT, tag v10.3.0, include/) -> /opt/trt103/include
# onnxruntime for the reference (CPU; works with the system numpy 1.21.5):
pip install --no-deps --target /opt/ort116 onnxruntime==1.16.3

# no environment variable: python3 -s (no user site), the wheels by option or by tools/with_pythonpath.py
native/build.sh --trt-root /opt/trt103 gate_net
python3 -s onboard/net_engine.py --trt-root /opt/trt103 build models/learned/X.onnx --out models/learned/X.laptop.engine --builder python
python3 -s tools/with_pythonpath.py /opt/ort116:/opt/trt103 SCRIPT.py ...      # a tool that imports onnxruntime / tensorrt itself
```

`--trt-root` points at the wheels' layout:

- `include/` (the headers);
- `tensorrt_libs/libnvinfer.so.10`;
- `nvidia/cuda_runtime` (cudart 12.6);
- `nvidia/cuda_nvcc/include` (the `crt/` headers the runtime wheel lacks).

`ros2_ws/build.sh` takes the same directory as `-DAIGP_TRT_ROOT`.

## 6. The latency bench under the full stack (on the board, props off)

The number that matters is tap-to-corners while the whole stack runs: camera, logger, estimator,
controller, and the V3 fallback on the frames that need it. Measure it on a dry run:

```
./run gollum course_0185 --config ../archive/learned.yaml          # --dry-run is the default: throttle idle
# hand-carry it on the pad and along gates 1-3, then end the run
python3 onboard/netdet_report.py <the run's folder>              # laptop, after ./run's fetch
```

Report `net_ms` p50 and p99. This is tap to corners: letterbox, inference, decode. It is the quantity the
10 ms bar is about. Also report `pose_ms`, `fallback_ms` on the fallback frames, `frame_ms`, and the
fallback share.

**Choose the power mode before benching.** Gollum's earlier detector benches ran at 25 W. The published Orin NX numbers for these networks (the KAIST and TII papers) were
measured at MAXN. That is the board's highest mode, with more power and heat.

- Read the current mode: `sudo nvpmodel -q`.
- Set a mode: `sudo nvpmodel -m <id>` (ids from `/etc/nvpmodel.conf`). Optionally add `sudo jetson_clocks`.

**This is your decision.** It affects battery, heat and the latency bar, and the code does not set it.
Bench in the mode you will fly, and write the mode next to the numbers.

## 7. What was measured on the laptop

**These are not Orin numbers.** The laptop is an RTX 4090 Laptop GPU under WSL. Its GPU was shared with a
training job and the CPU with other replays. The times are useful only relative to each other.

**C++ TensorRT against the Python reference.** 20 frames of Gollum 0185 and 20 of Bilbo 0044, tap to
corners (`flight_client/test_gate_net_native.py`). Corner errors are in 640x384 px.

| Model, engine | Same decode, bit for bit | Instances, ORT / TRT, all matched | Corner p50 / p99 / max |
|---|---|---|---|
| RTMO I8, FP32 engine (TF32 off) | 40 / 40 frames | 123 / 123 | 0.00002 / 0.0002 / 0.0005 |
| RTMO I8, FP16 engine | 40 / 40 | 123 / 123 | 0.10 / 0.40 / 0.70 |
| YOLOv8s-Pose, FP32 engine | 40 / 40 | all 410 corners | 0.00001 / 0.00006 / 0.00007 |
| YOLOv8s-Pose, FP16 engine | 40 / 40 | all 410 corners | 0.08 / **1.73** / **2.36** |

- **The C++ path adds nothing.** It equals the reference to rounding, and its decode is the Python's bit
  for bit.
- **RTMO's FP16 is inside the plan's 0.5 px bar.**
- **YOLO's FP16 is not inside it.** `--fp32-tail` brings its p99 to 1.09 px but leaves the max at 2.36 px;
  RTMO is unchanged by it. Most of the error is the network's own FP16 arithmetic, not the decode.

  If YOLO is the model that flies, the levers are mixed precision in the backbone or neck, or FP32
  (not measured on the Orin). Another option is to accept about 1 to 2 px on the corners before
  leave-one-out PnP.

**Replay of Gollum 0185** (`tools/replay/run.py one replay gollum_0185`). The detector's latency is a
fixed 23 ms on the virtual clock, so these numbers do not depend on the laptop's speed. The V1pV2 row is
the regression baseline; the check run of this branch reproduced it file for file. "Crossings" is the
scoreboard's course `crossing` maximum, the same counter for every row.

| | V1pV2 | V3 | learned I8, ORT FP32 | learned I8, C++ TRT FP16 |
|---|---|---|---|---|
| fixes/s, armed | 42.89 | 43.24 | 42.14 | 42.11 |
| accepted fixes, armed | 7023 | 7080 | 6900 | 6895 |
| NIS p50 / p95 | 0.047 / 1.526 | 0.049 / 1.515 | 0.038 / 0.537 | 0.038 / 0.552 |
| longest gap between fixes, armed (s) | 1.40 | 1.40 | 1.93 | 1.93 |
| time with lost_s >= 1 s, armed (s) | 15.80 | 15.60 | 16.80 | 16.80 |
| cross-track p50 / p95 (m) | 0.153 / 0.992 | 0.151 / 0.944 | 0.171 / 1.056 | 0.172 / 1.066 |
| crossings | 16 | 16 | 16 | 16 |
| arc length reached (m) | 206.19 | 207.61 | 208.91 | 209.10 |
| fallback frames | | | 238 of 4534 (5.2 %) | 235 of 4534 (5.2 %) |

In the C++ run, the net made 6838 of the accepted fixes over the whole log (`mapgate` method
`v2+net+...`), and the V3 fallback made 173.

The learned mode's fixes agree with the filter much better (NIS p95 0.55 against 1.5). It has slightly
fewer of them, one longer gap (1.93 s at 137 s), and about 2 cm more median cross-track. It reaches the
same crossings.

**Replay equality of the C++ path.**

- With an FP32 engine, the C++ TensorRT replay gives the reference's scoreboard exactly: 6900 fixes,
  NIS p95 0.537, cross-track p95 1.056 m, 238 fallback frames. Every log has the same row count. The
  estimate differs from the reference's by at most 0.04 mm in position and 0.0001 deg in yaw.
- The FP16 engine is the row in the table above.
- Running the FP16 C++ replay twice gave identical `est`, `course`, `cmd` and `assoc` files. Only the
  logged milliseconds differ.

**Laptop latency, relative only.** The PREFLIGHT self-test on the TensorRT FP16 engine, alone, measured
tap-to-corners p50 8.1 ms and p99 15.7 ms. Of that, the CPU letterbox was 1.2 ms, inference 7.8 ms, and
decode under 0.01 ms. **It fails the 10 ms bar on this loaded laptop GPU**; the bar is meant for the
board.

In the replay worker the C++ run measured:

| Stage | p50 (ms) | p99 (ms) |
|---|---|---|
| `net_ms` | 13.0 | 21.8 |
| `pose_ms` | 6.7 | 19.2 |
| `fallback_ms` (on its 5 % of frames) | 42.7 | 108 |

onnxruntime on the CPU took about 300 ms a frame.

## 8. Switching back

There is nothing to undo. The learned mode is only an overlay:

```
./run gollum course_0185                                      # V1pV2, the profile's detector
./run gollum course_0185 -- --gate-detector V3                # V3
./run gollum course_0185 -- --gate-detector V1pV2             # or name it on the command line
```

The engine and ONNX can stay in `~/models/learned/`; nothing reads them in another mode.

## 9. Board checklist (none of this has been done)

1. [ ] `./sync-drone.sh gollum push`. Read the `_gate_net_native: TensorRT headers ...` line of the board's
   build. Then `python3 -c "import _gate_net_native as m; print(m.trt_version())"` in `~/flight_client`
   prints `10.3.0`.
2. [ ] `deploy_net.sh gollum <onnx>`: the engine, the sidecar, the check.
3. [ ] On the board, run `flight_client/test_gate_net_native.py` against the Orin's engines
   (`DET_NET_TEST_ENGINE_SUFFIX=engine`; build the fp32 one with `--precision fp32
   --out ....fp32.engine`). It needs onnxruntime on the board; without it, step 4 is the check.
4. [ ] The self-test by hand (section 4): p50 and p99 on the Orin, idle. Write down the power mode
   (section 6).
5. [ ] Choose the power mode (section 6) and say which.
6. [ ] `./run gollum course_0185 --config ../archive/learned.yaml --check`, then the dry run.
   - PREFLIGHT shows `learned detector PASS`.
   - The console's `gate detector: mode learned ...` line appears.
   - The `learned_pad OK` event appears on the pad.
7. [ ] The latency bench under the full stack (section 6): `netdet_report.py`. Record `net_ms` p50 and
   p99 against 10 ms, and `frame_ms`.
8. [ ] The props-off pad check (`docs/runbooks/deploy-and-fly.md` section 3, as for any detector). Hand-
   carry the drone through gates 1-3 and compare the fixes against V1pV2's on the same walk.
9. [ ] Only then a flight, and that is the owner's decision.

## 10. Not done

- **The GPU letterbox.** The 960x540 tap is letterboxed on the CPU (about 1 ms on the laptop). A fused CUDA
  kernel and a CUDA graph around the engine are not written.
- **`DET_NET_REFINE`**, v2's edge refinement of the net's corners. Not wired up: `refine_all` has no
  binding, and it refines only edge-found corners.
- **A C++ pose and publish stage.** The net's corners reach v2's C++ pose through Python (`gate_corners`).
  There is no C++ FrameDriver that runs the whole learned frame, and no ROS node.
- **INT8.** Not attempted.
- **YOLO's FP16 corner error** (section 7).
- **The Orin.** Every number in this page is from the laptop.
