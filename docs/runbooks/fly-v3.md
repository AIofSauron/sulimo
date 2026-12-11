# Fly the V3 detector

V3 is the flown detector (V1pV2) plus nine parameter arms: five that passed their bars on the recorded
indoor flights, and four that fix the bad fits the rendered racing line showed and change nothing V1pV2
publishes on 0185 ([The V3 candidate](../V3_CANDIDATE.md), section 13). In the ROS 2 graph it is **one key of the run file**,
`launch: detector_mode: v3` (which resolves to the option `--gate-detector V3`), and another run file is another detector:

```
ros2 launch aigp_nodes drone.launch.py run:=runs/v3.yaml           # V3, on the profile 0185 flew; a dry run unless fly:=true
ros2 launch aigp_nodes drone.launch.py run:=runs/v1pv2_gsc.yaml    # V1pV2, what 0185 flew, with GSC beside it
```

!!! warning "Neither file is in the repository since 2026-12-10"
    Every file in `runs/planned/` flies ML + GSC (`runs/planned/v3.yaml` and `v1pv2_gsc.yaml` too, whatever their names say). Make
    `runs/v3.yaml` or `runs/v1pv2_gsc.yaml` from `runs/planned/ml_gsc.yaml` first:
    [Flying another detector](use-gsc.md#flying-another-detector).

!!! warning "Written for the Python launcher, removed 2026-12-08"
    This page was the checklist for `./run gollum course_0185 -- --gate-detector V3`. The launcher is gone and the commands below are
    the ROS 2 launch's. The console lines quoted in section 2 are the Python program's PREFLIGHT: **they were not checked against
    the ROS 2 graph's console**. V1pV2 without GSC, exactly what 0185 flew, has no detector mode and no run file.

Nothing is rebuilt to switch. The C++ is the same build for both; V3 changes only parameter
values, which the board applies at the start of each run.

!!! warning "What is NOT established"
    V3 has **never flown**. Every number for it comes from replays of one flight (Gollum 0185) and
    from synthetic lighting and blur variants of that flight's frames. Its per-frame cost on the
    Orin is **not measured**: section 3 below is the bench that measures it. The hardware steps in
    this page are a checklist to be done on the board, not a record that they were done.

## What the switch does

`--gate-detector V3` is a **preset** (`flight_client/detector_presets.py`), not a new code path:

| | value under V3 | under V1pV2 (`params.yaml` default) | what it is |
|---|---|---|---|
| `DET_V3_SEG_CHROMA` | on | off | a second, chromaticity segmentation for the shaded ring; its candidates are added only where no flown v2 sighting covers the blob. **C++ only** |
| `DET_V3_FILTER_COLOUR_GUARD_FIX` | on | off | the C++ localize filter skips its colour block when the flight's colour thresholds are all neutralised, as the Python filter always has |
| `DET_MERGE_IOU` | 0.6 | 0.5 | the per-blob merge's "same blob" bar |
| `DET_V2_FILTER_MIN_CONFIRMED` | 3 | 4 | refiner-confirmed corners a v2 pose needs |
| `DET_V3_PARTIAL_DIM` (`_GROW` 0.10, `_MAX_OFF_DEG` 30) | on | off | the partial fit's second chance on a dim ring at close range |
| `DET_V3_LOOSE_FIT_YIELDS` (`_PX` 4) | on | off | a range-trusted classical corner fit past 4 px yields its blob to v2's trusted fit of it (a near gate merged with one behind it) |
| `DET_V3_PARTIAL_UPRIGHT` | on | off | under `--gate-upright level`, the partial fit's vertical from the attitude; **no effect under `body`, which the board flies** |
| `DET_V3_SUBSET_CENTRE` | on | off | a clipped gate's bearing from its corners and its square shape, not the corners' mean |
| `DET_V3_PARTIAL_EDGE_ENDS` (`_MAX` 0.10) | on | off | no partial fit whose horizontal edge runs past a member (a gate seen through the opening) |
| `DET_V3_PARTIAL_RANGE_CONDITIONING` (`_LINE_END_PX` 1.0, `_SIGMA_MAX` 0.05) | on | off | a partial fit whose range sigma (its own line errors through the solve) is past 5 % of the range goes out bearing-only |

The detector's worker, the C++ frame and the ROS node all run mode **V1pV2** with those values.
The values go in with `params.setdefault` under the source label `derived: --gate-detector V3`,
so:

- an **explicit** `params:` value in a run yaml beats the preset. Example: the chroma arm off
  under V3 (the owner's option (c), [V3 candidate](../V3_CANDIDATE.md) section 2) is a run file
  of its own, a copy of that file with `params: {DET_V3_SEG_CHROMA: false}`. The Python program's PREFLIGHT then said
  `DET_V3_SEG_CHROMA off (NOT the preset's on: <the file>)`;
- every value, with its source, is in the run's `bundle.json` (`params`, `provenance.params`);
- V3 is **refused** at parse time with the camera and `--native off`: the chroma segmentation
  exists only in C++, and the Python v2 would fly without it.

Nothing compares `flight_client/detector_presets.py` and `flight_client/params.yaml` on the
board with this checkout before a launch (the launcher `./run`, which refused an unpushed board on a V3 run, was
removed on 2026-12-08): push first. The run's `bundle.json` records every parameter's value and its source.

## 1. Push and build (checklist)

- [ ] `./sync-drone.sh gollum push --wifi`, and watch for `native modules ready on the board`.
      The push builds `native/` on the board with `native/build.sh --if-changed`. With nvcc on
      the board (`/usr/local/cuda/bin/nvcc`) the v2 module is built **with** the CUDA dense
      stage (`--cuda auto`, the default).
- [ ] If the CUDA module did not build: `ssh gollum-wifi 'bash ~/native/build.sh --cuda 1 detector_v2'`.
      The course profile has `native_cuda: require`, so PREFLIGHT's `cuda dense stage` check
      refuses a CPU-only module.
- [ ] No other C++ change is needed for V3: every arm is in the modules `main` builds
      (`segment_v2.cpp`, `filter_v2.cpp`, `frame_v2.cpp`, `publish_v2.cpp`).

## 2. Check (props off, no battery needed for the first two)

- [ ] `python3 -s tools/ros2/bundle.py --run runs/v3.yaml --print`. Its `start_sequence options:` line must carry
      `--gate-detector V3`, and `detector_mode` must be `v3`.
- [ ] `ros2 launch aigp_nodes drone.launch.py run:=runs/v3.yaml` on the board (the dry run, props OFF). The Python
      program's console printed, in this order (not checked against the ROS 2 graph's console):

```
PASS native modules: estimator and detector (...) with the v2 corners, mode V3, cuda: Orin (sm_87) ...
PASS cuda dense stage: ...
gate source: the camera tap, every blob through observe_all (960 px wide), detector V3 (v2 in C++)
gate screens: DET_VERIFIED_ONLY ON (the publish gate), detector_mode V1pV2, localize filter on
detector V3 = V1pV2 + DET_V3_SEG_CHROMA on, DET_V3_FILTER_COLOUR_GUARD_FIX on, DET_MERGE_IOU 0.6, DET_V2_FILTER_MIN_CONFIRMED 3, DET_V3_PARTIAL_DIM on, DET_V3_PARTIAL_DIM_GROW 0.1, DET_V3_PARTIAL_DIM_MAX_OFF_DEG 30, DET_V3_LOOSE_FIT_YIELDS on, DET_V3_LOOSE_FIT_PX 4, DET_V3_PARTIAL_UPRIGHT on, DET_V3_SUBSET_CENTRE on, DET_V3_PARTIAL_EDGE_ENDS on, DET_V3_PARTIAL_EDGE_ENDS_MAX 0.1, DET_V3_PARTIAL_RANGE_CONDITIONING on, DET_V3_PARTIAL_RANGE_LINE_END_PX 1, DET_V3_PARTIAL_RANGE_SIGMA_MAX 0.05, DET_V3_EXPOSURE_NORM on, DET_V3_EXPOSURE_NORM_MODE 'local', DET_V3_EXPOSURE_NORM_REF 80, DET_V3_EXPOSURE_NORM_SIGMA_PX 60, DET_V3_EXPOSURE_NORM_ABOVE 185, DET_V3_EXPOSURE_NORM_BELOW 128
gate detector: mode V1pV2, DET_VERIFIED_ONLY ON (the publish gate), localize filter on in C++: range 2-18 m, reproj <= 2.8 px, confirmed >= 3, ..., C++ thresholds ok: ...; V3 arms in the modules: chroma segmentation on, colour-guard fix on, merge IoU 0.6, min confirmed 3, dim-ring partial on (grow 0.1, max off 30 deg), loose-fit yield on (4 px), levelled partial on, clipped-gate centre on, partial edge ends on (0.1 of the span), partial range conditioning on (end 1 px, bar 0.05 of the range), exposure normalisation on (local, ref 80, sigma 60 px, above 185, below 128)
```

  The `detector V3 = ...` line is what the run asked for; the `V3 arms in the modules:` line is
  what the detector's own process loaded. **They must agree.** `confirmed >= 3` in the localize
  filter's line is the min-confirmed arm reaching the C++. Under V1pV2 neither V3 line is printed
  (the run's record is then the one 0185 made) and the filter says `confirmed >= 4`.

- [ ] The props-off pad, as for any course run ([Deploy and fly](deploy-and-fly.md) section 3):
      `camera_pitch OK`, the start pose within its bounds, gate 1 `matched` from the first frames,
      `READY`. Hand-carry the drone through the first gates if the session allows and read the
      fix rate with `pad_run_report.py` against a V1pV2 hand-carry on the same day.

## 3. The Orin bench (before the first flight; the number V3 still owes)

On the laptop V3 costs **x1.24-1.36** of V1pV2's per-frame detector time (median +7 to +8 ms), all of
it the chroma arm; without that arm V3 costs the same as V1pV2 ([V3 candidate](../V3_CANDIDATE.md)
section 12, "Cost"). The Orin was last measured on V1pV2 alone (~49 ms a frame median at 25 W, PQ1
2026-09-19), so V3 on the Orin is unknown. Measure both on the board, with nothing else running:

- [ ] copy `camera.mkv`, `flight.aigplog` and `meta.json` of 0185 to `~/flightlogs/gollum/0185_auto/`
      on the board (165 MB);
- [ ] `sudo nvpmodel -q` and write the power mode down;
- [ ] the bench is a laptop tool, so give it the repository's layout on the board once: the board's
      home already is one (`~/flight_client`, `~/calibration`, `~/runs`, `~/native`) except that
      `onboard/` lives at `~/target`. From the laptop:
      `scp -r tools gollum-wifi:~/ && ssh gollum-wifi 'test -e ~/onboard || ln -s ~/target ~/onboard'`;
- [ ] `ssh gollum-wifi 'cd ~ && python3 -s tools/replay/det_bench.py ~/flightlogs/gollum/0185_auto --drone gollum --rounds 3 --orchestration both'`,
      then the same with `--board-budgets` (the course's `DET_V2_BUDGET_MS` 30 and the observe budgets,
      which cut v2's work short on a slow frame, as in flight). Each prints p50 / p90 / p99 / mean of
      the detector's per-frame time for V1pV2 and V3, each config in its own process, rounds alternated;
- [ ] for the cost of the chroma arm alone, add `--configs V1pV2,V3,V3+DET_V3_SEG_CHROMA=0`;
- [ ] while 0185 is on the board, the parity check on the board's own build (the CUDA dense stage and
      OpenCV 4.8, which no laptop check ran):
      `ssh gollum-wifi 'cd ~ && python3 -s flight_client/test_detector_frame_native.py --gate-detector V3 --flightlogs ~/flightlogs --start 3150 --frames 120'`
      must end `ALL SAME` (the Python orchestration against the C++ frame, every field).

There is no agreed bar for the Orin number yet; bring the tables to the owner. The serial bench is
not the flight's `det_ms` (0185's worker median was 23 ms with the CUDA stage, the frame pipelining
and the budgets), so compare V3 with V1pV2 on the same bench, not with the flight. If V3 is too slow,
the owner's options are unchanged ([V3 candidate](../V3_CANDIDATE.md) section 2): the chroma arm's
cheap gate to 1.0 (`params: {DET_V3_SEG_CHROMA_GAIN_MIN: 1}`), or the arm off
(`params: {DET_V3_SEG_CHROMA: false}`), both still under `gate_detector: V3`, which keeps the other
eight arms (and, on the laptop, all of V1pV2's speed).

## 4. Fly

- [ ] `ros2 launch aigp_nodes drone.launch.py run:=runs/v3.yaml fly:=true` on the board. A change for one flight is a copy
      of that run file with the key changed (commit it with the session's plan).
- [ ] After the run: the run's `bundle.json` `params` shows the nine
      arms with source `derived: --gate-detector V3`.

## Back to V1pV2

Launch another run file: a copy in mode `v1pv2_gsc` is V1pV2, with GSC beside it (`launch: detector_mode: v1pv2_gsc`, `gate_detector: V1pV2`).
No rebuild. Under the Python program the console then printed no `detector V3` line
and the localize filter's line said `confirmed >= 4`.

## V3 on the GPU, and its frame time (2026-11-14)

**Why V3 ran on the CPU.** The ROS build's `aigp_core` linked `native/detector_v2/cuda/mask_cuda_stub.cpp`, the stand-in
whose every entry point declines, so `vision_node` never used the GPU, whatever `DET_V2_GPU` said. Only the Python modules
(`native/build.sh --cuda auto`) ever compiled `mask_cuda.cu`. `aigp_core` now compiles it with nvcc where nvcc is (the
board's JetPack). Since 2026-11-17 a missing nvcc is a configure error and `AIGP_CORE_CUDA_ARCH` is `"87 89"` (the Orin's
sm_87 and the laptop's sm_89): see [V3's fast path](#v3s-fast-path-v3_cuda-on-by-default-2026-11-17).

**Two switches** (launch arguments, also run-yaml `launch:` keys, recorded in the bundle's `launch_settings`). Neither changes
a sighting:

| launch argument | default | what it does |
|---|---|---|
| `v3_classical_thread:=` | `true` | The classical stage (`FrameV1pV2::classical_part`) runs on its own thread, started right after the strong mask, beside v2's segmentation, corners and judge. `false`: after them, on the frame's thread, as before. |
| `v3_cuda:=` | `true` since 2026-11-17 (`false` until then) | V3's fast path ([below](#v3s-fast-path-v3_cuda-on-by-default-2026-11-17)); as of 2026-11-14, V3's per-pixel passes on the GPU: the strong mask's pixel pass and closes, the flown hysteresis head and close, `DET_V3_SEG_CHROMA`'s chroma test (half and full resolution) and its hysteresis, and the red dominance. `vision_node` logs `v3_cuda on: ...` or `v3_cuda off (CPU)` at start. |

Also, always on: DET_V3_WARM_FALLBACK's trigger reuses the exposure normalisation's smoothed-map peak instead of computing the
map again (exact; -1 ms a frame on the laptop).

**The GPU path** (`native/detector_v2/cuda/mask_cuda.hpp`):
- **Exact.** The kernels are integer-exact. The chroma law is the CPU's IEEE single operations in the CPU's order, with no
  fused multiply-add (`__fmul_rn` / `__fadd_rn`, nvcc `-fmad=false`; the CPU builds with `-ffp-contract=off`).
- **One image upload a frame.** FrameDriver binds the frame (`gpu::FrameBind`), and every stage reuses it.
- **Two GPU waits a frame:**
  - the strong mask, which also makes the dominance;
  - the flown hysteresis, which also makes the chroma half gate.

  The CPU's strong-mask flood fill sits between them, so they can't merge. A frame whose chroma gate passes adds two more.
- **Zero-copy on the Jetson** (`cudaDevAttrIntegrated`):
  - every output is a cv::Mat in a pooled `cudaHostAllocMapped` buffer that the kernels write in place;
  - the strong mask is read where it is;
  - the only copy is the frame, 1.5 MB, staged once.

  A discrete GPU copies to device memory and back.
- **Highest stream priority** (GSC runs at the lowest), and blocking-sync waits, so a waiting V3 frees its core.

**Equivalence.** V3's published rows are byte-identical to the serial CPU path on every frame:
- 0200 (1972 frames, 2500 ranged sightings);
- 0135 (2170, 2136);
- 0127 (910, 869).

This holds for `v3_classical_thread` on, for `v3_cuda` on in the copy path, and for `v3_cuda` on in the forced zero-copy
path. The checks:
- `colcon test --packages-select aigp_core`: `test_v3_cuda`, GPU against CPU byte for byte, in both I/O modes, the binding,
  and the two waits;
- `tools/replay/v3_rows_compare.py` (its own test is in the unit suite).

**Per-stage cost** (laptop, `v3_gsc_bench --prof 1`, 4 pool threads, budgets off; ms, p50 / p90 over the 5052 frames).
"Before" is the serial CPU path as in main.

| stage | before | after (classical thread + warm peak) |
|---|---|---|
| frame total | 21.2 / 32.9 | 15.7 / 26.9 |
| detect_v2 (segmentation + corners) | 12.2 / 22.3 | 13.4 / 24.1 (the classical stage runs beside it) |
| strong mask (pixel pass + its hysteresis CC/fill 1.7) | 2.5 / 3.7 | same |
| flown hysteresis (pixels 0.47, CC 1.6 / 3.6) | | same |
| chroma gate / new / CC | 1.1 / 1.4, 0 / 0.75, 0 / 1.3 | same |
| components 1.8 / 5.1, contours 0.33, corners 2.5 / 4.2 | | same |
| classical observe / partial | 1.6 / 8.4, 0 / 3.6 | off the critical path |
| exposure norm / warm fallback / dominance | 1.0 / 0.95 / 0.43 | 1.0 / 0 / 0.43 |

On one thread the CPU work is 26.4 / 42.9 ms a frame.

The GPU passes cost 0.50 ms a frame at 8 SMs (event-timed, queue full; 0.19 ms on all 76) against about 5.5 ms of one-thread
laptop CPU work.

**The v3_gsc frame, 8 cores** (`taskset -c 0-7`, the Orin NX 25 W's online cores; GSC E2 L FP16 at 8 SMs, 4 solver threads;
budgets as flown; 600 frames a log). Laptop ms, p50 / p90:

| arm | 0200 V3 latency (frame) | 0135 | 0127 | Orin V3 p50 / p90, F 3.05 (0200 / 0135 / 0127) |
|---|---|---|---|---|
| A serial CPU (as in main), one process with GSC | 18.9 / 21.3 (19.4) | 17.4 / 21.4 (18.3) | 14.6 / 21.5 (14.6) | 58 / 65, 53 / 65, 45 / 66 |
| B classical thread, CPU, one process | 12.1 / 14.0 (13.3) | 12.3 / 17.4 (16.4) | 12.7 / 20.0 (12.8) | 37 / 43, 38 / 53, 39 / 61 |
| C classical thread + v3_cuda, one process | 15.0 / 17.4 (16.4) | 15.2 / 20.0 (17.4) | 16.2 / 23.4 (16.2) | 36 / 43, 36 / 50, 38 / 57 (charged) |
| B2 classical thread, CPU, V3 beside a GSC process | 12.5 / 14.5 | 13.3 / 17.9 | 13.0 / 20.4 | 38 / 44, 41 / 55, 40 / 62 |
| C2 classical thread + v3_cuda, V3 beside a GSC process | 12.3 / 14.7 | 12.5 / 17.4 | 12.6 / 19.7 | 37 / 44, 37 / 52, 37 / 59 (charged) |

GSC alone at 8 SMs: 10.2 / 12.9 / 9.3 ms p50 on the laptop, 20-38 ms on the Orin at x2.15-2.92. The C rows wait for the GPU
3.7-4.7 ms a frame on the laptop (WSL, and GSC's kernels on the same 8 SMs); the C2 rows 1.0-1.3 ms.

**The Orin prediction.** V3 = CPU part x F + GPU kernels x G, where:
- the CPU part is V3's latency minus its GPU wait (WSL's paravirtual driver adds 0.3-1 ms a wait, which the Orin's native
  driver does not);
- F is 2.3 (this page's laptop rule), 3.05 (x 1984 / 1498, 25 W's CPU clock) or 3.97 (pessimistic);
- G is 2.15-2.92 (the 8-SM laptop GPU to 25 W).

The GPU path is charged 0.1 ms a wait and the frame's copy at 8 GB/s. Its predicted saving against the CPU path is p50 0.8-3.4 ms and p90 0.1-5.0 ms a frame at F 3.05 (0.4-4.9 / -0.2-5.7 over every F; without the charge 0.4 ms more).
That is under 3 ms, so **`v3_cuda` shipped off** on 2026-11-14 (superseded 2026-11-17: the fast path, below, is on by default). Turn it on and measure on the board (`v3_gsc_bench --v3-cuda 1` against `0`)
before relying on it. With `v3_cuda` off, V3 never touches the GPU, so the two-process form (vision_node + gsc_node) costs V3
nothing in GPU time-slicing; no one-process v3_gsc node is needed.

**What 30 fps at 25 W still needs.** The prediction (no board) puts V3 at 37-41 ms p50 on the central factor (28-31 ms at x2.3;
p90 43-62 ms), over the 33.3 ms floor. The options:
- **Not available:** a custom nvpmodel at 714-816 MHz (CPU at MAXN-class clocks). Flight is fixed at 25 W / 408 MHz GPU, never
  MAXN, no custom nvpmodel (Neel, 2026-11-22).
- **The remaining CPU stages on the GPU, or faster.** The strong-mask and hysteresis connected components (about 6 ms of
  one-thread laptop work) and the corner solves (`cor.solvesq`).

**The bench.** `v3_gsc_bench` (`ros2_ws/src/aigp_nodes`, an offline tool; its header lists the options) runs on a bundle
and a recorded run:

```
v3_gsc_bench --bundle B.json --repo . --run LOGDIR --modes v3,combined --v3-cuda 0|1 --v3-classical-thread 0|1 \
    --gsc-green-sms 8 --gsc-engine E --rows R.jsonl --stages S.csv --out O.json
```

Per frame, it writes the wall time of each stage, the GPU kernel time (`gpu_kernels`), the GPU wait (`gpu_wait`) and the
GPU calls (`gpu_calls`). `--rows` writes every published sighting at 17 digits, for `tools/replay/v3_rows_compare.py`.

## V3's fast path: v3_cuda on by default (2026-11-17)

Neel, 2026-11-16: "move as much as you can to the GPU, its ok if its not bit perfect as long as it works". `v3_cuda:=true` is now
the default and turns on **V3's fast path** (`gv2::v3_fast()`, `gate_v2_core.hpp`). `v3_cuda:=false` is the exact CPU reference,
byte-identical to the 2026-11-14 path. The section above still describes the GPU passes; this one says what was added and how
it was judged.

**What the fast path is.** Each item runs only with v3_cuda on, except where marked "both paths":

| stage | change | exact? |
|---|---|---|
| strong mask and flown hysteresis | the 2026-11-14 GPU passes (above) | yes |
| hysteresis keep / drop / low-fill close; seg components | **on the GPU** in the hysteresis' own launch (`cuda/comps_cuda.cuh`, `v3_gpu_comps`): run-segment union-find, per-component area / box / strong count / Euler holes, per-component crops; `segment_from_mask` traces each component's crop on the pool instead of two whole-frame `findContours`; any disagreement falls back to `findContours` | rows identical |
| chroma gate and chroma CC | run-length components (`runs_v2.hpp`) instead of label images | yes |
| exposure normalisation's map | max(B, G, R) and INTER_AREA's weights in one pass, no float plane | to float rounding |
| per-component loop and strong restore (seg comps) | on the 4-thread pool, merged in contour order (both paths) | yes |
| corner solves (`pose::solve_square`, leave-one-out) | fixed-size IPPE and LM (`corners_pose_fast.cpp`) instead of `cv::solvePnPGeneric` | to 1e-7 m |
| classical lane: chamfer distance transform and blurs | on the GPU (`cuda/lane_cuda.hpp`); the partial fit and the red mask's chroma hysteresis by runs (both paths) | yes |

The corner solves stay on the CPU. They form serial chains inside each candidate (refine, rank, derive, refine-all,
leave-one-out rounds), so one GPU batch a frame would need 3-6 waits at about 0.1 ms each against about 11 µs per solve on
the CPU.

**The works bar** replaces byte identity for the non-exact stages. It is scored per frame against the CPU reference on
0200 / 0135 / 0127, not 0185:
- correct ranged fixes: no net loss;
- wrong rows the filter receives: no increase;
- per-gate and any-gate longest gap between valid updates: not worse;
- matched poses within 1 cm / 0.2°.

`tools/replay/v3_works_bar.sh` ran it (the script and the GSC acceptance harness it drives are at the tag
`archive/pq2-full-research`; its steps are `tools/replay/v3_works_bar.py`):
1. the C++ bench's `--rows` over whole logs, the same `FrameDriver` that vision_node builds;
2. rows converted to the V3 parquet;
3. the GSC acceptance harness's v3gsc mode, with `bd_arms`, `gsc_replay --native-est`, `anygap` and `fbmsb`;
4. a 360p contact sheet of the changed-verdict frames.

The result, fast path against reference:

| log | correct ranged fixes (gained / lost) | wrong rows (new) | worst any-gate gap s | matched pose |
|---|---|---|---|---|
| frodo_0200 | 1937 / 1937 (0 / 0) | 28 / 28 (0) | 1.433 / 1.433 | within 5e-5 m, 0.000° |
| gollum_0135 | 999 / 999 (0 / 0) | 6 / 6 (0) | 8.330 / 8.330 | same |
| gollum_0127 | 222 / 222 (0 / 0) | 0 / 0 (0) | 0.084 / 0.084 | same |

- No verdict changed, so the contact sheet is empty.
- About 1150 of the 5052 frames differ only in digits beyond the fifth decimal of a pose: the solves and the exposure map.
- `v3_cuda:=false` is byte-identical to the reference on all 5052 frames.
- V3's rows are the same at 1, 4 and 8 pool threads, on both paths (0200, whole log).

**The v3_gsc frame, 8 cores, predicted for the Orin NX at 25 W.** Setup:
- `taskset -c 0-7`, GSC E2 L FP16 at 8 SMs, budgets as flown, 600 frames a log, 2026-11-17's tree;
- `v3_gsc_bench --timeline`;
- the prediction formula of the section above: CPU part × F, plus GPU kernels × G, plus 0.1 ms a wait;
- the classical lane's own GPU wait is left in the CPU part, so the prediction is pessimistic.

Two processes is the flown form: vision_node beside gsc_node. Orin V3 ms, p50 / p90, at F 3.05 / G 2.5:

| | 0200 | 0135 | 0127 |
|---|---|---|---|
| CPU reference (`v3_cuda:=false`), two processes | 31.6 / 37.9 | 33.7 / 49.3 | 36.4 / 53.4 |
| **fast path (`v3_cuda:=true`), two processes** | **21.8 / 26.1** | **22.8 / 30.6** | **22.3 / 33.3** |
| fast path, one process with GSC | 21.4 / 27.6 | 21.9 / 29.3 | 25.2 / 36.5 |
| fast path, two processes, at F 2.3 / G 2.15 | 16.8 / 20.1 | 17.6 / 23.6 | 17.2 / 25.7 |
| fast path, two processes, at F 3.97 / G 2.92 | 27.9 / 33.5 | 29.2 / 39.2 | 28.5 / 42.5 |

- **The 33.3 ms bar.** The two-process fast path meets it at p50 and p90 on all three logs at the central factor, and at every
  factor at p50. At the pessimistic factor the p90 is over, by 0.2-9 ms.
- **Against the CPU reference** it saves 10-14 ms at p50 and 12-20 ms at p90.
- **Laptop figures.** The fast path's V3 frame is 7.4-7.7 ms at p50 (8.7-11.4 at p90), with 2-3 GPU waits a frame and
  0.9-1.2 ms of kernels at 8 SMs.
- **GSC beside V3.** GSC's own latency changes by +0.6 to +1.0 ms at p50 on the laptop with the fast path in one process; V3's
  streams have the highest priority and GSC's the lowest. The two-process GSC figures are noisier: -3 to +4 ms at p50 over a
  few hundred overlapping frames.
- **What decides 30 fps** is the factor at which the Orin's CPU really runs: about 2 ms of p90 margin at F 3.05 on 0127. Run
  `v3_gsc_bench` on the board before relying on it.

**It fails loudly instead of running on the CPU** (Neel 2026-11-17: "Can it instead fail if it can't find the cuda? That sounds
like it's going to silently pass over a core feature"):
- **Build.**
  - `aigp_core` with `AIGP_CORE_CUDA` ON (the default) and no nvcc is a configure **error** naming the paths it searched. The
    CPU stub comes only from an explicit `-DAIGP_CORE_CUDA=OFF`, with a warning banner.
  - `aigp_nodes`: gsc_node, the ML nodes, mode_probe and the benches fail the configure without nvcc, TensorRT or
    ament_index_cpp, unless `-DAIGP_GPU_NODES=OFF`.
  - Kernels are built for `AIGP_CORE_CUDA_ARCH` / `AIGP_GSC_CUDA_ARCH` = `"87 89"`, one `-gencode` each: the Orin NX (JetPack
    6.2, CUDA 12.6) and the laptop. An older build directory's cached `native` is replaced.
- **Start-up.** With `v3_cuda:=true` on a stub build or with no device, all three of these refuse with the reason:
  - the launch (`mode_probe --v3-gpu-info`);
  - vision_node;
  - `FrameDriver` itself.
- **Mid-run.** If a CUDA error retires the module, the frame runs on the CPU and is counted (`DriverFrame::gpu_error`,
  `gpu_errors`, `gpu_run`). vision_node logs a rate-limited ERROR, then "V3 running on CPU" after 30 frames in a row, and
  reports `v3_gpu_errors` and `last_error` at exit. There is no mode switch. `kAbortOnGpuFailure` in `frame_driver.cpp` (one
  line) makes it an abort instead.
- **Record.** The bundle's `launch_settings` records `v3_gpu_built`, `v3_cuda_active` and `v3_threads`, and vision_node logs
  them at start. `v3_threads` is V3's pool: auto, min(4, hardware threads − 2), which is 4 on the Orin NX.
- **Tests.**
  - `tools/ros2/test_cuda_required.py` (configure);
  - `tools/ros2/test_mode_probe.py` (a stub build with `v3_cuda:=true` aborts the launch);
  - the gtests `test_v3_cuda` (start-up rule), `test_v3_runs`, `test_v3_solve`, `test_seg_comps`, `test_v3_lane` and
    `test_v3_gpu_comps`.

**Orin compatibility.**
- Every kernel is compiled for sm_87.
- Registers ≤ 64 a thread; shared memory ≤ 21.5 KB a block.
- Intrinsics are sm_70 and up (ballot, match_any, reduce_add).
- Every GPU output is mapped host memory on an integrated GPU (`cudaDevAttrIntegrated`), so nothing is copied.
- The device scratch is about 26 MB at 960 px.
- Not measured on a board (no Jetson until the final). Run `v3_gsc_bench --v3-cuda 1` against `0` on the Orin before relying
  on the prediction.

## The frame deadline (2026-11-17)

vision_node takes `frame_deadline_ms` (launch `frame_deadline_ms:=`, default `33.3`, `0` off), the same parameter as every other
detector stage: V3's observe budget is capped so the frame publishes within that many ms of vision_node picking it up, whatever
`DET_V2_BUDGET_MS` / the observe budgets say (the smaller wins). The camera topic keeps one picture, so a slow frame never queues the
next; the rows keep their capture stamp and the estimator applies them at that time. `det_stats:=FILE` writes the stage's times from
pick-up, frames cut and overruns. Details and evidence: [Use GSC, The frame deadline](use-gsc.md#the-frame-deadline).

## Evidence (replays, laptop, WSL Ubuntu-22.04, the board's toolchain)

See the V3 deployment section of [The V3 candidate](../V3_CANDIDATE.md#12-deployment-the-switch-the-parity-proof-and-the-replays)
for the tables: the parity proof (Python against C++), 0185 and its indoor variants replayed with
V3 and V1pV2, the frame-level containment, and the laptop cost.
