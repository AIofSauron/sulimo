# GSC (the out-of-frame net) in real time on the Orin NX: design and prediction

!!! warning "Power mode fixed: 25 W (2026-12-06)"
    The Orin flies at 25 W, GPU 408 MHz, as flown at PQ1 (Neel, 2026-11-22): never MAXN or MAXN_SUPER, and no custom
    nvpmodel. The power-mode options below are NOT available; every budget must fit 25 W.

Written 2026-11-09, before the kernels. Goal (Neel): GSC runs live on the Orin NX 16 GB (JetPack 6.2; 8 Ampere SMs at 918 MHz,
8 x A78AE) with no Python on the per-frame path. Outputs need not match the CPU chain bit for bit; they must be at least as accurate
(pre-registered bar: `tools/amodal_corners/gsc/rt/ACCEPTANCE.md`).

## Where it starts (17520eb)

| item (one picture, laptop i9 single thread) | ms | Orin, predicted |
|---|---|---|
| net, FP32 TensorRT (laptop RTX 4090 Laptop: 2.4 ms with copies) | 2.4 | 25 |
| stage 1 solve_group (IPPE RANSAC 256 draws, MSAC, LM refines) | 41 | |
| E2h seeded basins (about 25 refines a chosen group) | 33 | |
| E2f print scoring | 16 | |
| E2g (reference refine, IPPE twins, FFT c_frame) | 13 | |
| Python glue (decide_e2d, group choice, bd_inst, rows) | 11 | 35 |
| chain total, 6 x 4 threads, live graph | 33 p50 / 70 p95 | 110-130 |

The parity-exact CUDA path was no faster: about 14 host round trips a picture, 43 % of LM refines failed certification and were redone on
the CPU, and the Python glue stayed.

## Plan: the easiest Orin-compatible steps first, measured after each, stop at real time

"Real time" here: every camera frame (30 Hz) or, at worst, 15 Hz with no loss on the bar; capture -> row p95 within the estimator's
out-of-sequence window (0.15 s, the gpn preset) including the ~30 ms image arrival.

1. **(a) FP16 net.** TensorRT engine built on the device from the ONNX (FP16; INT8 calibrated on non-0185 sim + real frames only if FP16
   misses the bar). Decode (softmax, argmax, the p >= 0.3 cell compaction) on the GPU; only the cells (a few thousand) come back.
2. **(b) GPU resize.** The node's own 1920x1080 -> 640x360 INTER_AREA tap (an exact 3 x 3 box mean) and the 640 x 384 canvas on the GPU:
   one 6 MB H2D (pinned; zero-copy on the Orin's unified memory), no CPU resize, no JPEG round trip.
3. **(c) No Python.** The decision layer (decide_e2d with the print / E2g / E2h / NN checks, borrow, attitude refs, kind from the map,
   bd_inst, bd_pub A3, near-owner, sighting fields, the estimator-pose record) in C++ (`native/gsc/gsc_decide.*`, `gsc_chain.*`); a C++
   rclcpp node (`gsc_node`) with the TensorRT C++ runtime replaces gsc_node.py + gsc_worker.py.
4. **(d) GPU FP32 solver, no certification, capped.** The existing kernels (MSAC supports, LM refines, print registrations) used directly
   in FP32: no CPU re-certify, no FP64 polish, a bounded LM iteration count. All jobs of all groups of one stage go out in one round
   (the batcher already packs concurrent jobs: one H2D, one launch per kernel kind, one D2H, one sync), so a picture costs about five
   rounds (stage 1 supports, stage 1 refines (1-2 speculative waves), E2f+E2g, E2h), not ~14 plus CPU redo. Deterministic seeded RNG
   (the C++ draws, seeded per capture); never FP64 on the GPU.
5. **(e) only if (a)-(d) miss:** IPPE hypotheses on the GPU (closed form, one thread per draw), c_frame by direct autocorrelation on
   the GPU, persistent kernel / CUDA graph per picture.

## Orin prediction method

- GPU: laptop kernel time x 20 for throughput-bound kernels (FP32 cores x clock: 9728 x 2.0 GHz against 1024 x 0.918 GHz = 20.7;
  DRAM 576 against 102 GB/s = 5.6 for memory-bound ones), x 8 for latency-bound small launches (fewer blocks than the laptop's 76 SMs:
  only the clock and the 8-SM fill matter), plus 30 us per round trip (launch + sync on Tegra). Pessimistic: x 30 / x 12 / 60 us.
- TensorRT net: laptop compute time x 15 (FP16 tensor, 4090 Laptop ~ 15x the Orin NX's dense FP16), pessimistic x 25; checked
  against published Orin NX numbers for nets of the same GFLOP count.
- CPU: thread CPU time x 2.3 (A78AE at 2.0 GHz against the i9's P-cores), pessimistic x 3; at most 4 of the 8 cores for GSC (the
  main net's pre/post, V3, the estimator and ROS keep the rest).

## Predicted after (a)-(d) (to be replaced by measurements)

| item | Orin p50 | pessimistic |
|---|---|---|
| resize + canvas + decode (GPU) | 0.5 ms | 1 |
| net FP16 | 10-12 ms | 18 |
| solver GPU (about 5 rounds, ~300 refines, ~8M MSAC cell terms) | 4-6 ms | 10 |
| solver CPU (IPPE 256 draws/group, rings, c_frame, decisions), 4 cores | 12-20 ms | 30 |
| capture -> row (image arrives ~30 ms after capture) | ~65 ms | ~95 |

GPU budget a 33 ms frame: main net 6-8 + GSC net 10-12 + solver 4-6 = 20-26 ms: 30 Hz fits with little margin; pessimistic 36 ms does
not, and GSC then runs on every other frame (15 Hz). The gap cost of 15 Hz and 10 Hz is scored with the bar (GSC rows thinned offline).

## Measured (2026-11-09, laptop) and the Orin prediction from it

What landed:
- **(a) and (b).** An FP16 engine. The GPU resize, canvas and decode (`native/gsc/net`). No JPEG round trip.
- **(c) No Python.** `gsc::Chain` and the C++ node `ros2_ws/src/aigp_nodes/src/gsc_node.cpp`.
- **(d) The FP32 GPU solver.** `gsc_fastpath.hpp` / `cuda/gsc_fast.cu`: IPPE, supports, LM refines and print registrations on
  the GPU, the stage's jobs batched per call, one sync a call, no CPU re-certify, no FP64.
- **(e) Partly.** IPPE on the GPU, and c_frame by direct autocorrelation.

**Per picture, laptop (RTX 4090 Laptop, i9), frodo 0200 (436 pictures; `rt/run_chain.py`, `prof_rt`).** The CPU reference
chain is at the top. Below it, the real-time chain, one picture at a time, at 1 thread and at 4 group threads (mean / p50 / p95,
ms):

| stage | CPU chain | 1 thread | 4 threads |
|---|---|---|---|
| net (960 px tap in, FP16; H2D, resize, TRT 1.11, decode, D2H) | 11.7 p50 (FP32, CPU resize + JPEG) | 1.8 | |
| prep (keep, groups) | | 1.5 / 1.1 / 3.3 | 1.3 / 1.1 / 2.6 |
| stage 1 (IPPE draws, supports, refines) | 41 (1 thread) | 3.0 / 2.3 / 8.0 | 1.8 / 1.4 / 3.9 |
| E2f print + E2g | 29 | 10.7 / 7.4 / 26.1 | 6.5 / 4.7 / 18.5 |
| E2h | 33 | 1.5 / 1.4 / 2.7 | 1.1 / 1.1 / 1.9 |
| decisions | 11 (Python) | 0.26 | 0.30 |
| chain total | 99 p50 | 16.9 / 13.0 / 36.8 | 11.1 / 8.7 / 25.9 |

The work behind a picture (mean):
- 14.1 GPU round trips (calls = syncs), 17.2 launches, 0.3 MB in each direction.
- 797 IPPE draws, 98 refines (897 LM iterations), 964 print registrations.
- GPU time measured at the host, launch and sync included: IPPE 0.74, refines 3.16, print 0.79 ms. Total about 4.2 ms of sync
  wait. CUDA API calls cost 0.53 ms a picture.
- Process CPU: 18.4 ms a picture at 1 thread, of which about 14 ms is CPU work (the rest is spin-waiting in syncs); 20.2 ms at 4
  threads.
- The largest CPU item is E2f's print preparation (masks, searches, the picture blur) and E2g's IPPE twins.

**In the live graph** (`gsc_node`, ml_gsc replay of 0200, the main net beside it on the same GPU):
- Every frame is solved: 1613 of 1618 and 1664 of 1668.
- Compute p50 16 / p95 31 ms. Of that, the net is 2.5 ms and the chain 13 / 28 ms.
- Capture -> rows p50 65-69 / p95 127-146 ms. Of this, 26 ms is the image arrival and most of the rest is the wait for the main
  net's row of the same frame (the near-owner rule).
- The CPU node (gsc_node.py + gsc_worker.py) took compute p50 56 / p95 112 ms and capture -> rows p50 120 / p95 187 ms, and it
  solved 870 of 1304 frames.

**Orin NX prediction (method above; no board to measure on, 2026-11-09).**

| item, per frame | laptop | factor (central / pessimistic) | Orin central | pessimistic |
|---|---|---|---|---|
| GSC net FP16 compute | 1.11 | x15 / x25 | 16.7 | 28 |
| net copies, resize, decode | 0.45 | x5.6 (memory) / x8 | 2.5 | 3.6 |
| refines (few blocks, serial LM: latency-bound) | 3.16 | x2.2 clock, x1.5 SM sharing = x3.3 / x8 | 10.4 | 25 |
| IPPE draws | 0.74 | x3.3 / x8 | 2.4 | 5.9 |
| print registrations | 0.79 | x5.6 (memory) / x20 | 4.4 | 16 |
| round trips (14) | | 30 / 60 us | 0.4 | 0.8 |
| **GSC GPU total** | 6.3 | | **37** | **79** |
| main net (doc estimate) | | | 6-8 | 8 |
| **GPU a frame** | | | **43-45** | **87** |
| GSC CPU work (one picture, 4 group threads, critical path) | 11.1 wall | x2.3 / x3 on the CPU share | about 25-30 wall, 33 CPU-ms | 40 wall |

Two verdicts follow from this:
- **CPU.** About 1.1 cores at 30 Hz, so it fits within 4 cores. One picture's wall time (25-30 ms central) is at the edge of a
  frame; the node solves the newest frame and skips the rest.
- **GPU.** 43-45 ms a frame against 33 ms. **30 Hz does not fit in the central prediction: it misses by 10-12 ms (about 35 %).**
  - The GSC net is the largest item (17 of 37 ms). That is the 15x laptop-to-Orin FP16 factor applied to a 1.1 ms laptop
    inference, more than the 10-12 ms the plan assumed.
  - The latency-bound refines come next.
  - At this load GSC on the Orin gets about 20-22 Hz central, and 10 Hz pessimistic.
  - Running GSC on every 2nd frame (15 Hz) fails acceptance line 4 (GSC valid fixes 490 -> 304 in ml_gsc), so thinning is not
    the way out.

What closes the gap, in order:
1. The net's input or precision: INT8 (calibrated on non-0185 real + sim frames, checked against the bar), or a smaller canvas.
2. Refines restructured to one warp per refine, without block-wide syncs in the LM loop, and the whole picture as one CUDA graph.
3. The print scorer's CPU preparation moved to the GPU.

The first measurement on the board replaces this table. The optimistic case still misses: a clock-only factor (x2.2) on the
whole solver and x15 on the net give about 30 ms of GSC GPU work, or 36 ms a frame with the main net. (This table adds every
item serially; the second pass below overlaps them and re-anchors the net's factor.)

## Second pass (2026-11-09): overlap, the fusion-input policy, INT8, half rate, a smaller canvas

All scored on the bar (`rt/ACCEPTANCE.md`), against the CPU chain under the same policy, on 0200 / 0135 / 0127 in both modes.

**The fusion-input policy (Neel 2026-11-09), kept.** GSC runs on every frame, in parallel with the primary (V3 or the main
net); its rows go to the fusion only on frames where the primary published no range-trusted sighting (`gsc_policy:=frame`,
the node's default; `score_modes.sh --policy frame`).
- CPU chain, frame against owner policy: the gaps are identical; wrong rows 36 -> 35 (v3_gsc), 15 -> 15 (ml_gsc). GSC's valid
  fixes fall 163 -> 89 and 490 -> 309, by construction: every dropped fix is on a frame the primary already ranged.
- The live form (FP16, GPU picture, GPU solver) against the CPU chain, both under the frame policy: **lines 1-4 pass.** GSC
  valid 89 -> 93 and 309 -> 315; filter-received invalid rows 34 -> 33 and 14 -> 13.
- Frames where the primary has no ranged fix (share / longest run): v3 0200 7.9 % / 1.43 s, 0135 20.0 % / 4.33 s, 0127 4.8 % /
  1.40 s; ml 0200 13.6 % / 2.00 s, 0135 24.6 % / 7.17 s, 0127 36.9 % / 3.70 s.
- Live replay of 0200 (ml_gsc, overlap pipeline, frame policy): 1631 of 1637 frames solved, worst gap 1.433 s and 5 gaps over
  0.25 s (both equal to the CPU chain in process), 97 % of the published rows fused, wrong 3, compute p50 16 / p95 31 ms.

**Overlap, kept.** The node runs the net of frame n+1 on its own stream while the solver works on frame n (a net thread, a
solver thread, a publisher thread; newest wins at each hand-off). No GPU contention with the main net was seen on the laptop.

**INT8, rejected.** Post-training INT8 (entropy calibration on frodo 0199/0196 and gollum 0134/0136, 120 frames each; never
0185 or a test log; `rt/build_int8.py`) breaks the regression heads: wrong rows 36 -> 43 (v3) and 15 -> 24 (ml), 0127 ml worst
gap 0.084 -> 0.203 s, centres move p50 9 cm. It is no faster on the laptop (1.20 against 1.06 ms). Written options: INT8 with
the regression heads kept in FP16, or quantisation-aware training.

**Half rate (GSC on every 2nd frame, frame policy), fails.** Lines 2 and 3 pass. Line 1 fails on 0200 ml_gsc: a new 0.266 s
gap (t 354.26-354.52 s) that the full-rate GSC closes, 6 gaps over 0.25 s against 5, and the worst gap 1.433 -> 1.466 s.
Line 4 fails by construction: GSC valid 89 -> 53 and 309 -> 213.

**A smaller canvas (E2 L as trained, run at 512 x 320, no retraining), fails.** The net is fully convolutional, so the same
weights export at any canvas. The raw output is resampled onto the 640 grid's cell centres, with ctr's pixel offsets scaled
by 1/s and its log depth by + log s. The 640 x 384 control through the same path reproduces the live form (lines 1-4 pass,
93 / 314 valid). At 512 x 320:
- line 1 holds;
- line 2 fails on 0127 ml_gsc (GSC carries that log): fused median 7.0 -> 7.9 cm, p90 12.5 -> 14.9 cm;
- line 4 is one fix short in v3_gsc (88 against 89).

  Against 640, the centres move p50 3-4 cm and the covariance trace grows 1.2-1.5x, with about 4 % fewer rows. The overlays
  show the same gates, a few cm apart at 8-17 m. A smaller canvas needs a net trained at that canvas. The laptop gains
  nothing from it: TensorRT FP16 is 1.27 / 1.28 / 1.30 ms at 640 x 384 / 512 x 320 / 448 x 256, because batch-1 inference
  there is bound by latency, not compute.

**The Orin prediction, revised (central / pessimistic, ms of GPU a frame).** Two changes from the first table:
- **The net's factor.** E2 L is 14.9 GFLOP. The published Orin NX 16 GB FP16 figure for YOLOv8s (28.6 GFLOP, 640 x 640) is
  7.9 ms (Seeed / Ultralytics). FLOP scaling gives about 4 ms for E2 L; central is taken at 8 ms (x2 for the stride-4 decoder's
  memory traffic). Pessimistic keeps the x15 laptop rule, 16.7 ms. The laptop's 1.1-1.3 ms is latency-bound (the canvas test
  above), so x15 on it overstates.
- **Overlap.** In one process, the net of frame n+1 overlaps the solver of frame n. The solver's kernels are few-block and
  latency-bound, so they share the SMs: GSC's GPU time is about the solver's 17.6 ms plus about 30 % of the net's.

| GPU per frame | central | pessimistic |
|---|---|---|
| GSC net + copies/resize/decode | 8 + 2.5 | 16.7 + 3.6 |
| GSC solver (refines, IPPE, print, round trips) | 17.6 | 47.7 |
| GSC with overlap | about 21 | about 54 |
| main net (15.4 GMAC, about YOLOv8s) | 8 | 12 |
| **ml_gsc, GSC every frame, main net time-sliced in its own process** | **about 29 (fits 33)** | **about 66 (about 15 Hz)** |
| ml_gsc with both nets in one process (component container, streams overlap) | about 25 | about 58 |
| ml_gsc, GSC half rate (fails the bar) | about 19 | about 39 per frame (GSC itself at 15 Hz) |
| **v3_gsc: GPU (GSC only)** | **about 21** | **about 54** |

(Superseded by the third pass below: the main net's row was wrong, and the GSC rows used host time, not GPU time.)

**V3 mode, CPU.**
- V3 on the laptop: det_ms p50 32-43 / p95 55-80 ms a frame (0200, 0135, 0127; `v1pv2_frames`, one thread, budgets off). That is
  about 75-100 ms a frame on the Orin's A78AE (x2.3), so V3 needs about 3 cores in frame-parallel to keep 30 Hz.
- GSC's CPU work is about 33 CPU-ms a frame (about 1.1 cores).
- v3_gsc needs about 4-4.5 of the 8 cores. One picture's GSC wall time is 25-30 ms central.

**The triggered form (fallback plan: GSC runs only after the primary misses a frame).** Its rows come one primary latency
later: main net or V3, then GSC's 21 / 54 ms. On average it costs the miss fraction of GSC's GPU time:
- ml: 14-37 % of frames, so about 8 + 0.37 x 21 = 16 ms central;
- v3: 5-20 % of frames.

During a miss stretch GSC runs on every frame, so the stretch costs what always-on costs (29 / 66 ms). The longest stretches
are 7.17 s (0135 ml) and 4.33 s (0135 v3). The triggered form saves average power, not the worst case.

**Verdict.** With overlap, the central prediction fits 30 Hz (about 29 of 33 ms in ml_gsc, 21 ms in v3_gsc). The pessimistic
one does not (about 15 Hz). The pessimistic case is the solver (48 of 54 ms), not the net. So neither half rate nor a smaller
canvas fixes it, and both fail the bar anyway.

If the board measures near the pessimistic case, the node's newest-wins hand-offs drop GSC to the rate it can sustain, which
costs about what half rate costs (one 0.27 s gap on 0200). The next steps then, in order:
1. Refines as one warp per refine, without block syncs in the LM loop.
2. The picture's solver calls as one CUDA graph (14 round trips -> 1).
3. The print scorer's preparation on the GPU.

Written options, not built:
- INT8 with the heads kept in FP16, or QAT.
- A net trained at 512 x 320.
- Sharing the pv6 trunk with the main net. This needs a retrain of the main net's heads on a shared trunk, and saves one
  trunk (4.9 of E2 L's 7.4 GMAC).

**0185, scored once at the end (read-only; nothing fitted or tuned on it).** The live form against the CPU chain, both under
the frame policy:
- **Lines 1-4 pass.**
- Worst gap 4.599 = 4.599 s (v3_gsc) and 3.699 = 3.699 s (ml_gsc); gaps over 0.25 s 12 = 12 in both modes.
- Fused median / p90 within 0.2 / 1.4 mm.
- Wrong rows 70 -> 68 (v3) and 24 -> 14 (ml); GSC valid 174 -> 179 and 372 -> 383.
- The gap lists match except for one-frame (33 ms) shifts at two gap edges.

Under the owner policy, the same pair fails the strict single-log sums by one:
- v3: invalid 75 -> 76, valid 296 -> 294;
- ml: gaps over 0.25 s 10 -> 11, from a new 0.267 s gap at t 184.18 s.

On 0185, the frame policy itself, against owner on the CPU chain, gives:
- fewer wrong rows: 70 against 75 (v3), 24 against 28 (ml);
- the same worst gaps;
- in ml_gsc, 12 gaps over 0.25 s against owner's 10.

Rows (live form against CPU, 0185):
- 7597 against 7760 published, 7490 matched;
- centres p50 1.0 / p90 6.1 cm; covariance trace ratio p50 1.09.

Inputs: V3 by `v3det.sh gollum_0185_auto`; the main net by the P arm's chunks merged (`d85.sh`'s merge); the 0185 frames,
calibration and flown tilt +1.31 as `cscore.sh`.

## Third pass (2026-11-09): GPU time by CUDA events, the refine kernel, the main net, top-K

**GPU time is now measured, not inferred.** The fast path's counters time each call's kernels with CUDA events, after the H2D and
after the last launch (`fast_counts()["gns_*"]`). The first two passes multiplied the host's submit-to-sync time by the Orin
factors. That host time also holds the copies, the launch and, mostly, the host's wake-up from the blocking sync (WSL), none of
which is GPU occupancy. The figures below use the kernels' own time and count the round trips separately (30 / 60 us each on the
Orin).

**The refine kernel (kept, `66712a2`).** 0200, 441 pictures, the live form, 4 group threads, kernel ms a picture:

| kernel variant | IPPE + MSAC | refines | print | total |
|---|---|---|---|---|
| block a refine, before | 0.48 | 2.59 | 0.50 | 3.56 |
| one WARP a refine (dropped) | 0.32 | 3.02 | 0.30 | 3.64 |
| block a refine, solve and column picks in registers (kept) | 0.35 | 2.01 | 0.28 | 2.65 |

- **One warp a refine is slower.** With up to 1500 cells, a lane's share of each pass (4x a block thread's) is the critical path.
- **What helped: keeping the work in registers.** The 6 x 6 solve, the rotation update and each cell's column picks now stay in
  registers. This needed fully unrolled loops, and selects in place of R[k] with a runtime k, because an indexed array lives in
  local memory.
- **The bar passes unchanged** (lines 1-4; 0200 / 0135 / 0127, both modes, policy frame, against the CPU chain): GSC valid 93 /
  315 against 89 / 309, invalid 33 / 13 against 34 / 14.
- **Work per picture:** 14.5 round trips, 100 refines (932 LM iterations), 1030 print registrations and 817 IPPE draws.

**GSC on the Orin, from the kernel times.** Factors: IPPE and refines x3.3 central / x8 pessimistic, print x5.6 / x20, round
trips 30 / 60 us.

| | central | pessimistic |
|---|---|---|
| solver | 1.2 + 6.6 + 1.6 + 0.4 = 9.8 ms | 2.8 + 16.1 + 5.6 + 0.9 = 25.4 ms |
| GSC a frame, net overlapped (30 % of its 10.5 / 20.3 ms) | **about 13 ms** | **about 32 ms** |

v3_gsc fits 30 Hz in both cases. GSC is its only GPU work: 32 of 33 ms pessimistic, about 36 before the refine fix.

Written options, not built (the solver work stopped here on 2026-11-09, because v3_gsc fits):
- **A fused LM pass.** Each trial's single pass gives its cost and, if the step is accepted, the next iteration's normal
  equations: one pass an iteration instead of two, with the same LM.
- **Batching and CUDA graphs.** Batch the GPU calls across a picture's groups, and run each phase as a CUDA graph: 14.5 round
  trips a picture down to about 4.
- **Print preparation on the GPU.** Move the print scorer's per-hypothesis preparation to the GPU: the pixels, the masks, and the
  nine searches' arrays.

**The main net, measured (GPU idle, TensorRT 10.3 Python API; same ONNX as the ML-port branch).** GPU compute per frame:

| engine | GPU compute |
|---|---|
| FP32 | 9.81 ms |
| FP16 | 5.11 ms |

- **It does run in FP16:** 172 of 226 layer outputs are FP16, and TensorRT keeps a few layernorm and attention reductions in
  FP32.
- **The input is not the cause.** Shapes are static and the input is 1 x 3 x 384 x 640.
- **The cost is the pose head (the DCC) on all 1200 anchors.**
  - It is memory-bound work: Myelin add / transpose / resize fusions, the x_fc / y_fc MatMuls over 192 x and 256 y bins, Sin and
    Cos bin encodings, and the GAU.
  - The DCC is about 51 % of the profiled time; the six conv_pose convolutions are about 9 %.
  - The net's 15.4 GMAC would take about 0.2 ms at this GPU's FP16 rate, so the analogy with YOLOv8s (and its 8 ms Orin figure)
    was wrong.
- **Orin estimate, split by the per-layer profile.**
  - Factors: the conv share x6.3 (E2 L's 8 / 1.27 ms) and the rest x5.6 (bandwidth, 576 against 102 GB/s); pessimistic x15
    overall.
  - That gives about **30 ms central / 77 ms pessimistic**. The ML-port agent's 72 ms is about the pessimistic case.

**Top-K anchors before the pose head (`tools/learned/export/topk_head.py`, `7c0f354`).**
- **It is exact.** Every DCC node keeps the anchor axis a batch axis, which the tool checks on the graph before it rewrites
  anything:
  - the GAU attends over one anchor's 8 keypoint tokens;
  - its norms, the bin softmax and every reduction run over the last axes;
  - the bin encodings read the anchor's own box.

  The neck's encoder attends over the stride-32 map before the anchors exist; it is untouched.
- **K = 128.** On every frame of 0200 / 0135 / 0127, at most 67 anchors score above tau 0.4 and at most 47 above 0.5. The 128th
  score is at most 0.156, so the cut never came closer than 61 anchors to dropping one above 0.4.
- **Strict FP32 check** (no TF32, every 2nd frame, 2526 frames): the decoded instances are identical on every frame at tau 0.4
  and 0.5, and the kept keypoints agree within 0.001 px.
- **FP16 against the strict FP32 reference:** the top-K FP16 engine is closer to the FP32 reference than the full FP16 engine.

  | FP16 engine | keypoints p50 / p99 | keypoints max | frames with the same instance set |
  |---|---|---|---|
  | full | 0.26 / 0.74-0.96 px | 37 px | 962 / 1057 / 448 |
  | top-K | 0.02 / 0.06-0.51 px | 6.4 px | 953 / 1065 / 449 |
- **Laptop, GPU idle:** FP16 5.11 -> **2.38 ms**; FP32 9.81 -> 2.95 ms.
- **Per-layer, what is left:** the conv share is 64 % (the conv_pose convolutions run on the full maps), the rest 36 %. Orin
  estimate about **14 ms central / 36 ms pessimistic**.
- **Done (02b3be8):** the C++ decode on K rows (`anchor_idx`) and top-K as the default engine (`net_topk 128`; `net_topk:=0`
  or `net_engine:=` for the full graph). No frame of 0200 / 0135 / 0127 saturated (all 128 rows above tau).

**The ml_gsc bar through the C++ path** (`ml_detector_run`, FP16, tau 0.5; `ml_cpp_rows.py convert`; `score_modes.sh --policy frame
--ml-dir`; the C++ fast GSC pub on all three logs):

| main-net rows (ml_gsc) | worst gap 0200 / 0135 / 0127 s | gaps > 0.25 | sb med / p90 m, 0200 | wrong (sb) sum | GSC valid sum |
|---|---|---|---|---|---|
| Python batch parquet (sc_rw) | 1.400 / 8.330 / 0.084 | 5 / 4 / 0 | 0.0362 / 0.0855 | 15 | 315 |
| Python, TensorRT FP32 | 1.400 / 8.330 / 0.084 | 5 / 4 / 0 | 0.0355 / 0.0860 | 15 | 304 |
| C++ FP32 (the ML port's) | 1.400 / 8.330 / 0.084 | 5 / 4 / 0 | 0.0352 / 0.0868 | 13 | 287 |
| C++ FP16, full graph | 1.400 / 8.330 / 0.084 | 5 / 4 / 0 | 0.0353 / 0.0850 | 13 | 288 |
| **C++ FP16, top-K 128** | 1.400 / 8.330 / 0.084 | 5 / 4 / 0 | 0.0354 / 0.0872 | 13 | 287 |

- **Top-K against the full graph, both C++ FP16:** lines 1-3 pass; GSC valid 287 against 288 (the strict sum misses by one).
- **Lines 1-3 pass against the CPU base. Line 4 does not:** GSC valid falls from 309 to 287. The C++ FP32 rows do the same (287),
  so it was not FP16 or top-K. It was the row converter, not the port: `ml_detector_run` did not write `verdict_reason`, and `bd_arms.py` lets a main-net row freed by the verdict ("ext_bg_behind", 18 rows on each of 0200 and 0135) not own the frame, so GSC fills it. Without the column every freed row owned its frame and GSC was used less. With `verdict_reason` exported (2026-11-09) the C++ FP32 rows score 110 / 95 / 99 = 304 GSC valid, wrong 5 / 10 / 0, identical to the Python TensorRT rows. The numbers in this paragraph and the C++ rows of the table above are from before the fix. The total valid fixes fall by 11 on 0200 (1856 -> 1845) and by 7 on 0135 (911 -> 904),
  and the wrong rows fall too (15 -> 13). The worst gaps do not change. This belongs to the ML port's per-frame diff
  (`ml_cpp_rows.py diff`: about 10 trusted flips on 0200).
- **Live ROS replay of 0200, ml_gsc, top-K default:** worst gap 1.400 s, 5 gaps over 0.25 s, fixed 0.0329 / 0.0865 m, wrong 4,
  GSC valid 95. This matches the in-process result above.

**ml_gsc on the Orin, GPU ms a frame (main net and GSC in separate processes, time-sliced):**

| main net | central | pessimistic |
|---|---|---|
| full (1200 anchors) | 30 + 13 = **43** | 77 + 32 = **109** |
| top-K 128 | 14 + 13 = **27, fits 33** | 36 + 32 = **68, about 15 Hz** |

The pessimistic ml_gsc is now about half the main net and half GSC. What is left:
- the conv_pose convolutions on the full maps: INT8 for the convolutions only, or a lighter pose branch, which needs retraining;
- the GSC solver options above;
- running both nets in one process, so their streams overlap.

## Fourth pass (2026-11-09): the pessimistic ml_gsc case, by power mode

**The power mode sets the GPU clock, and 25 W is the slowest 8-SM mode.** NVIDIA's table for the Orin NX 16 GB (Jetson Linux
developer guide, Platform Power and Performance, r36.4 / r36.4.3):

| nvpmodel mode (id) | GPU TPCs (SMs) | GPU max | CPU |
|---|---|---|---|
| MAXN (0) | 4 (8) | 918 MHz | 8 cores, 1984 MHz |
| 10W (1) | 2 (4) | 612 | 4, 1190 |
| 15W (2) | 2 (4) | 612 | 4, 1421 |
| 25W (3) | 4 (8) | **408** | 8, 1498 |
| Super flash config only: MAXN_SUPER (0) / 40W (4) | 4 (8) | 1173 | 8, 1984 / 1498 |

- EMC is 3200 MHz in every mode except 10W.
- Our boards ran at 25 W (RUNTIME.md, fly-v3.md). The earlier "612 MHz" pessimistic case matches no mode: 612 MHz comes only
  with 4 SMs.
- The net anchor (Seeed, reComputer J4012, JetPack 5.1.1, so no Super mode) does not state its power mode. It is taken as
  MAXN at 918 MHz. If it was measured at 25 W, every figure below is pessimistic by 2.25x.
- The GPU parts are scaled by clock: x2.25 from MAXN to 25 W, x0.78 to MAXN_SUPER.

**Per-kernel laptop GPU time (diagnostic build: CUDA events between the launches, ONE group thread so no other stream's
kernels fall between the events; 0200, 441 pictures, ms a picture):**

| kernel | launches a picture | blocks a launch | full supports, old print | preemptive (i) + (ii) |
|---|---|---|---|---|
| k_ippe | 3.2 | 4 (64 threads) | 0.222 | 0.222 |
| k_sup | 3.2 | 512 / 64 | 0.040 | 0.042 |
| k_sup_pre + k_top | 1.8 | 128 + 1 | - | 0.021 + 0.038 |
| k_print | 3.0 | 341 / 24 | 0.301 | 0.061 |
| k_print_pre + k_top | 3.0 | 85 + 1.5 | - | 0.337 + 0.044 |
| k_refine | 8.3 | 12 | 2.0 (4 threads) | unchanged |

**A correction to the earlier solver basis.** The earlier note charged all of "IPPE + MSAC" (0.33 ms) at k_sup's 512-block wave
factor (clock x 7-9.5). Most of it is k_ippe, which is 4 blocks: it fills no more SMs on the Orin than on the laptop, so it
scales by the clock only. The corrected IPPE + MSAC at MAXN is 0.47 + 0.59-0.80 ms, not 4.8-6.6.

**(i) Preemptive MSAC (48c974a; Nister 2003).**
- How it works: each IPPE pose is scored on every 8th cell (one warp a pose), a bitonic sort picks the best 64, and only those
  get the full support. The refine candidates are read off the full supports.
- Cell evaluations a picture: 640.8k -> 125.4k full + 92.5k subset.
- The bar: the published rows are byte-identical to the full-support chain on 0200 / 0135 / 0127, for both 8,64 and 8,96.
  Lines 1-4 pass for v3_gsc and ml_gsc.
- The candidates check on 0200: the first candidate never moves. The candidate sequence differs in 79 of 779 solves at 8,64.
  As a sanity check that the setting reaches the chain, 8,8 and 8,16 change 21 and 11 rows.
- Orin, MAXN, work-scaled from the old k_sup (0.92-1.25 ns a cell evaluation) plus k_top's latency: 0.28-0.35 ms against
  0.59-0.80. That is small, because k_sup was small. (Here and below, "work-scaled" means the old kernel's Orin time scaled by
  the ratio of work done, and "latency floor" means the laptop time x clock, which no kernel goes below.)

**(ii) The print registrations.**
- One pass over the pixels, with sums shifted by the first pixel's prediction, so a constant B gives exact zeros. This
  halves the texel reads.
- Preemptive registrations: every shift is correlated on every 4th pixel (one warp a shift, at least 256 pixels), and the full
  correlation is computed for each search's best 16 shifts only.
- Texel reads a picture: 4.33M -> 0.75M.
- The bar: rows byte-identical for one-pass alone, 4,8 and 4,16. Lines 1-4 pass.
- The check on 0200: a search's maximum moved in 14 of 2018 searches at 4,8 and in 6 at 4,16 (the default). Even top 1 changes
  a single row, so the print score rarely decides a published row on these logs.
- On the laptop it is slower: 0.30 -> 0.44 ms a picture. The 85-block pre kernel sits about one block an SM there, so it is
  latency-bound.
- On the Orin, 85 blocks fill the 8 SMs in one wave. The estimate is the larger of the latency floor (0.44 x 2.1 = 0.93 ms) and
  the work-scaled old print (0.53-1.13 ms): 0.9-1.1 ms at MAXN, against 2.5-6.0.

**One process (d), measured on the laptop and dropped as a GPU lever.**
- The test: an offline harness ran the main net back to back on its own stream while GSC ran 200 pictures, in one CUDA context.
- Top-K net: the net lost 6.0 ms a picture to GSC's 5.0 ms of GPU work, so nothing was hidden (-21 %). Full net: +12 %.
- On the Orin, only k_refine, which is latency-bound at 1.5 blocks an SM, could co-reside with the nets' kernels.
- So the pessimistic figures below take no overlap credit. The central ones take up to 3-4 ms. The shared-memory DDS hop stays.

**INT8, (a) and (b).** Calibrated on 266 canvases from non-test logs, never 0185.
- **(a) i8a: the main net's backbone and neck INT8, with the stem and the heads FP16** (`int8_qdq.py`, 077fa10). Lines 1-4 pass
  against the FP16 top-K default. The laptop speed is unchanged. It stays selectable (`net_engine:=...top128.i8a.engine`), not the
  default.
- **(b) The GSC net's trunk INT8:** it misses the strict sums by 1-3 rows, so it is rejected.

**ml_gsc on the Orin, GPU ms a frame, after (i) + (ii)** (nets anchored on YOLOv8s: x4.1 central, x4.1 x 1.3 pessimistic;
solver lower / upper bounds; target 33):

| mode | solver central / pessimistic | ml_gsc central, FP16 / i8a | ml_gsc pessimistic, FP16 / i8a | v3_gsc pessimistic |
|---|---|---|---|---|
| 25 W (408 MHz) | 13.7 / 18.0 | 36-45 / 32-41, **misses** | 59 / 53, **misses** | 31 |
| MAXN (918) | 6.3 / 8.4 | 16-20 / 14-18 | **26 / 24, fits** | 14 |
| MAXN_SUPER (1173, Super flash only) | 5.1 / 6.8 | 13-16 / 11-14 | 21 / 19 | 11 |

- At MAXN both cases fit, with 7-9 ms of margin pessimistic.
- At 25 W the nets alone are 31 / 41 ms (central / pessimistic). No solver work closes that gap: it would need a lighter main
  net or a retrain.
- The mode is a power and thermal decision (Neel). MAXN also raises the CPU from 1498 to 1984 MHz. **Decided 2026-11-22: 25 W, never
  MAXN; the MAXN rows are not available.**
- The first pass's x15 rule (27 / 68) is superseded by this per-kernel basis. These are still predictions; a board run replaces
  them.

## Fifth pass (2026-11-09): ml_gsc at 25 W, a design pass (no training, no board)

Neel keeps the 25 W budget, so ml_gsc must fit 33 ms pessimistic at 25 W. Stock 25 W gives 59 ms pessimistic and 36-45 ms
central (fourth pass). The options below are ranked; every figure is a prediction.

**(4) Dropping frames does not pass the bar, so the budget has to be met.**
- The test: `rt/throttle_rows.py` applies newest-frame-wins at a given service time to the full-rate rows. It thins the GSC pub
  rows and the main net's C++ rows separately, from the camera clock (`t_cap_s`). The thinned rows are then scored on the bar
  (policy frame).
- Without throttling (1 ms) it reproduces the full-rate summary: lines 1-4 pass.

| case (each node newest-wins) | main net / GSC rate | ml_gsc line 1 against full rate |
|---|---|---|
| 25 W pessimistic, time-sliced (main 55 ms, GSC 62 ms) | 18 / 16 Hz | **fails**: 0127 worst gap 0.084 -> 0.533 s, 8 gaps over 0.25 s (0 before); 0200 6 gaps against 5; line 3 +1 wrong |
| the same with a 25 ms phase | 18 / 16 Hz | identical |
| the same, i8a rows (main 44 ms) | 23 / 16 Hz | fails: 0127 0.533 s, 7 gaps; 0135 5 against 4 |
| 25 W central (main 42 ms, GSC 48 ms) | 24 / 21 Hz | fails narrowly: worst 1.400 -> 1.466 s (0200), 0.084 -> 0.136 s (0127); no new gap over 0.25 s |
| main net every frame, GSC on what is left (179 ms) | 30 / 5.6 Hz | fails: 0127 0.536 s, 10 gaps |

The v3_gsc columns of those runs are not a case: v3_gsc fits at 25 W, see below.

**DLA coverage, from the ONNX graphs** (`tools/learned/export/dla_coverage.py`). It applies the TensorRT 10 DLA layer rules, with
Q/DQ folded.
- **Main net, top-K graph:** 5.82 GMAC.
  - The backbone and neck carry 4.12 GMAC (71 %) on DLA-able layers. As exported they form 2 DLA subgraphs and 10 hand-offs.
  - What breaks them:
    - the SPP max-pools 9 x 9 and 13 x 13 (the DLA allows windows up to 8);
    - the neck's encoder: one attention layer on the stride-32 map, with MatMul, LayerNorm and Erf, on the GPU;
    - shape-computed Slice and Concat.
  - The fixes need no retraining:
    - pool9 = pool5 o pool5 and pool13 = pool5 o pool5 o pool5 (stride 1, same padding), an exact rewrite;
    - constant-fold the static-shape subgraphs.
  - That leaves backbone (DLA) -> encoder (GPU) -> neck convs (DLA) -> heads (GPU): about 4-5 hand-offs.
  - All DLA-able layers together would cover 77 %, but in 24 subgraphs with 59 hand-offs, so the heads stay on the GPU.
- **GSC E2 L:** 7.43 GMAC, 100 % on DLA-able layers. As exported: 4 subgraphs, 16 hand-offs.
  - What breaks them: the same SPP pools; a shape-computed Resize (it constant-folds to a 2x nearest); the global
    context branch (ReduceMean, Gemm, Sigmoid: tiny); and one dilated depthwise conv (dilation 4, pad 4 > kernel 3).
  - After the fixes: about 2 subgraphs and 4-6 hand-offs.
- **DLA speed:**
  - Published DLA numbers are all on AGX Orin. ResNet-50 runs at 2037 img/s on 2 DLAs. cuDLA YOLOv5 at 672 runs at 410 FPS
    INT8 on one DLA at 1.33 GHz.
  - Scaled to the Orin NX DLA clock (614.4 MHz, the same at 25 W as at MAXN), that is about **1.1-1.9 TMAC/s INT8 per core**.
    FP16 is about half or less.
  - For comparison, the GPU at 25 W runs about 0.8 TMAC/s FP16 (the YOLOv8s anchor x 408 / 918).
- **Can't be built or measured here.** It needs `trtexec --useDLACore N --allowGPUFallback` on the board (TensorRT 10.3).
  Explicit Q/DQ INT8 on the DLA and the SiLU reformats (INT8 Sigmoid runs as FP16) need checking there.

**v3_gsc at 25 W: confirmed, if V3 runs frame-parallel.**
- **2026-11-14:** frame-parallel V3 is ruled out (no frame-parallel V3, 2026-11-10). V3's serial frame, with the classical stage on its own thread, is predicted at 37-41 ms p50 at 25 W on 8 cores beside GSC. `vision_node` had been linked to the CUDA stub, so V3 never used the GPU; its GPU path now exists but is shipped off, since it is worth under 3 ms a frame. See [fly-v3.md, "V3 on the GPU"](../runbooks/fly-v3.md#v3-on-the-gpu-and-its-frame-time-2026-11-14).
- **2026-11-17:** V3's fast path (`v3_cuda:=true`, now the default) moves the hysteresis components, the segmentation's components, the chamfer maps and the exposure map to the GPU or to run-length code, and the corner solves to fixed-size code. It passes the works bar on 0127 / 0135 / 0200 with no fix gained or lost and no new wrong row. It is predicted at 21.8-22.8 ms p50 and 26.1-33.3 ms p90 at 25 W on 8 cores beside a GSC process (F 3.05), against 31.6-36.4 / 37.9-53.4 for the CPU path. A build without CUDA fails, and `v3_cuda:=true` without a GPU refuses to start. See [fly-v3.md, "V3's fast path"](../runbooks/fly-v3.md#v3s-fast-path-v3_cuda-on-by-default-2026-11-17).
- **GPU:** GSC alone, 31 ms pessimistic.
- **CPU:** 8 A78AE at 1498 MHz.
  - V3: 61-67 ms a frame median, from the board's V1pV2 49 ms at 25 W x 1.24-1.36. The x2.3 laptop rule gives 75-100 ms.
    That is 1.8-3.0 cores at 30 Hz.
  - The GSC chain: about 25 laptop CPU-ms a picture (process CPU, prof2), about 1.7 cores.
  - Fusion and ROS: about 0.5 core.
  - Total 4-5.2 of 8 cores, if V3's frames run in parallel (latency 2-3 frames). A custom mode with 4 cores would not carry
    v3_gsc.

**Ranked plan, ml_gsc at 25 W** (pessimistic: nets x4.1 x 1.3, solver upper bounds, no overlap credit; target 33):

| # | option | GPU ms pessimistic / central | what decides it | cost |
|---|---|---|---|---|
| 1 | custom nvpmodel mode under the 25 W cap: GPU 816 MHz (FP16 net) or 714 MHz (i8a), 4 CPU cores at about 1.2-1.5 GHz, EMC 3200 | 30 / 23 (816, FP16); 31 / 24 (714, i8a); 612 MHz misses pessimistic (39 FP16 / 36 i8a) | a board run (below) | a config file and an hour on a board |
| 2 | DLA: main backbone + neck i8a INT8 on DLA0, GSC trunk FP16 on DLA1, the rest on the GPU, stock clocks | 31-35 / about 25 on the GPU; the DLA stages 2.6-5 ms (main) and 8-19 ms (GSC) run alongside, adding latency, not GPU time | board builds; i8a on the DLA scored on the bar | SPP rewrite and constant-folding (tooling), engine build code, board time |
| 2+1 | DLA with the GPU at 510-612 MHz | 21-28 | both of the above | both |
| 3a | retrain: GSC's heads on the main net's trunk (-4.9 of 7.4 GMAC) | 50 / 34 alone; with option 2 about 31-33 (frees DLA1) | the cheap test below | head training on frozen features: hours; a full joint fit: about a day |
| 3b | retrain: lighter main net (width x0.75, or 512 x 320 input) | 51-53 alone; 3a + 3b about 41-44 | the current net exported at 512 x 320, no retraining, on the bar | a full retrain: 1-3 GPU-days |
| - | not asked, no training: the fused LM pass (one pass an iteration, not two) | the refines are 12.4 of the solver's 18 ms; about -4 to -6 | laptop kernel times and the bar | a day of CUDA |
| 4 | frame dropping | fails the bar (above) | - | - |

**Notes on option 1.**
- Every number in this note is extrapolated, not measured.
- The nvpmodel "budget" is not enforced. What is enforced is the VDD_IN over-current limit: 25 W average (OC2) throttles the
  CPU and GPU to 50 %, and 30 W instantaneous (OC3) throttles them to 87.5 %. A custom mode must therefore stay clearly under
  25 W in the real load.
- The only public GPU power data point is NVIDIA's own two modes: 40 W (GPU 1173 MHz) and 25 W (408 MHz) with the same 8 CPU
  cores at 1498 MHz, EMC and DLA. Their 15 W budget difference is the GPU's.
- With P ~ f^1.5-2, 408 -> 816 MHz costs +6.3-7.0 W of budget and 408 -> 714 costs +4.3-5.0 W.
- Taking 4 of 8 cores offline and the rest to about 1.2 GHz saves about 2-5 W at full load. Less in practice, because ml_gsc
  leaves the cores half idle.
- Lowering EMC is not an option: the DCC is memory-bound.
- So 714 MHz is plausible, 816 is marginal, 918 is unlikely.
- Board test, on a replayed or bench load (0200-like ml_gsc), for 10 minutes or more after thermal soak:
  - tegrastats: VDD_IN average and peak, VDD_CPU_GPU_CV, VDD_SOC, GPU / EMC load, temperatures;
  - `cat /sys/class/hwmon/*/oc*_event_cnt` (or the INA3221 device's counters) stays 0;
  - the GPU clock stays at the cap (no thermal or OC throttle);
  - ml_gsc frame times meet 33 ms at the 99th percentile.

**Notes on option 3a.**
- The main net's neck maps (640 x 384 input, the same as GSC's canvas) feed GSC's cell heads in place of E2 L's trunk.
- **Cheap offline test before any long training:**
  - fit GSC's heads on the frozen main-net features, on non-test logs, for 1-2 GPU-hours;
  - score lines 1-4.
- **Go:** GSC valid and wrong within the bar's tolerance of today's.
- 3a matters mostly as an addition to option 2. Alone it does not reach 33.

Sources: [Seeed, YOLOv8 with TensorRT on Jetson](https://wiki.seeedstudio.com/YOLOv8-TRT-Jetson/) (Orin NX 16 GB, YOLOv8s
FP16 7.94 ms); [NVIDIA forum, measured against theoretical latency on Orin NX](https://forums.developer.nvidia.com/t/nderstanding-real-world-latency-vs-theoretical-estimates-on-jetson-orin-nx-for-yolov8s/308749);
[NVIDIA Jetson Linux developer guide, power modes (r36.4.3)](https://docs.nvidia.com/jetson/archives/r36.4.3/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)
(modes, custom nvpmodel.conf, the OC limits); [TensorRT 10.x, working with DLA](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-with-dla.html)
and [DLA layer restrictions](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dla-layer-restrictions.html);
[NVIDIA Deep-Learning-Accelerator-SW](https://github.com/NVIDIA/Deep-Learning-Accelerator-SW) (AGX Orin DLA throughput by mode);
[cuDLA YOLOv5 on Orin](https://developer.nvidia.com/blog/deploying-yolov5-on-nvidia-jetson-orin-with-cudla-quantization-aware-training-to-inference/).

## Sixth pass (2026-11-11): ml_gsc in one process, two streams, measured at 8 SMs

**What was built.** `ml_gsc_node` (`ros2_ws/src/aigp_nodes/src/ml_gsc_node.cpp`, launch `ml_gsc_combined:=true`): the camera, the
main net and GSC (the same three classes as `ml_vision_node` + `gsc_node`) in ONE process.
- Both TensorRT engines run on the same frame, each on its own stream: the main net's at the device's highest priority (-5),
  GSC's net and the solver's at the lowest (0).
- The main net publishes its sightings the moment its frame is done. Nothing in its path waits for GSC.
- GSC's cascade rule (`gsc_policy:=frame`) reads the main net's frames in process: `GateDetectorNode::on_publish` calls
  `GscNode::primary_frame`, the function the `/vision/sightings` subscription calls in `gsc_node`.
- **Default on the drone since 2026-11-11** (`drone.launch.py`: `ml_gsc_combined:=true`; `:=false` is the two-process graph). The
  replay and gazebo launches keep the two-process default. The mode is `ml_gsc` either way. With v3 / v3_gsc the switch is ignored
  (a console note), so the drone default never blocks those modes. The self-check times the form that runs (`mode_probe --form
  one|two`, [the runbook](../runbooks/mode-probe.md)); the bundle's `ml_gsc_form` (form_run, combined, gsc_green_sms) records it.
- `gsc_green_sms:=N` (diagnostics only, default 0: off): a parameter of `ml_gsc_node`, passed through the launch (`gsc_green_sms:=8`, one
  process only; refused with the two-process graph). The whole process runs in one CUDA green context of N SMs
  (`gsc::fast::set_green_sms` + `green_bind`; every CUDA thread binds it). `mode_probe` and `ml_gsc_bench` take `--gsc-green-sms N`; the
  verdict's `inputs.gsc_green_sms` and the bundle's `ml_gsc_form.gsc_green_sms` record it. No environment variable is read for it.
  `GSC_GREEN_SMS` is unchanged: `gsc_node`'s solver threads only, as before.

**Equal: bit for bit on every frame both processed.** gollum_0127, gollum_0135 and frodo_0200 through `replay.launch.py`, two runs
of each form a log.
- The replay at `time_scale:=0.25`: `log_replay_node` owns `/clock`, the graph runs on use_sim_time, so both detectors take
  (nearly) every frame and no row goes stale.
- `gsc_att:=log`: GSC takes the recording's estimator attitude instead of the live estimator's, and keys its RANSAC draws on the
  recording's capture time. Without it, two runs of the SAME two-process graph already differ: the live estimator's state depends
  on which rows it fused and when, and the draws' key moved with each launch's session clock.
- `gsc_dump:=` per frame, compared by `tools/ros2/ml_gsc_combined_check.py`. Frames match only on the same capture (stamps
  within 10 us after the session shift; the same capture's stamps agree to the ns). A 1 ms window paired neighbouring captures:
  0135 has a burst of three captures within 1.3 ms, and which of them the mkv source hands out depends on its 2 ms poll.

| log | pair | main-net frames in both: identical | GSC frames compared: identical | rows to the fusion (common frames) |
|---|---|---|---|---|
| gollum_0127 (910 frames) | two-process A vs two-process B (the floor) | 888 / 888 | 888 / 888 | 261 = 261 |
| | one-process A vs one-process B | 907 / 907 | 908 / 908 | 265 = 265 |
| | two-process A vs one-process A | 899 / 899 | 899 / 899 | 265 = 265 |
| | two-process B vs one-process B | 896 / 896 | 896 / 896 | 261 = 261 |
| frodo_0200 (1973 frames) | two-process A vs two-process B (the floor) | 1949 / 1949 | 1946 / 1946 | 255 = 255 |
| | one-process A vs one-process B | 1968 / 1968 | 1967 / 1967 | 255 = 255 |
| | two-process A vs one-process A | 1961 / 1961 | 1959 / 1959 | 255 = 255 |
| | two-process B vs one-process B | 1956 / 1956 | 1954 / 1954 | 255 = 255 |
| gollum_0135 (2171 frames) | two-process A vs two-process B (the floor) | 2166 / 2166 | 2166 / 2166 | 345 = 345 |
| | one-process A vs one-process B | 2168 / 2168 | 2168 / 2168 | 345 = 345 |
| | two-process A vs one-process A | 2167 / 2167 | 2167 / 2167 | 345 = 345 |
| | two-process B vs one-process B | 2166 / 2166 | 2165 / 2165 | 345 = 345 |

- Every compared frame is identical bit for bit: sightings, GSC instances before the rule, the cascade verdict, kept rows, fresh.
- Not compared, by construction: frames the main net took in one run only (0-20 a pair; its newest-frame rule, and which capture of
  a burst the source handed out). They change GSC's verdict on that frame.
- The two-process main net took 896-899 of 0127's 910 frames, 1956-1962 of 0200's, 2167 of 0135's. The one-process one took
  907-908, 1968-1970, 2168: the in-process hand-off loses fewer.

**Timing: `ml_gsc_bench`** (laptop RTX 4090, the probe clip, 2 x 300 frames a mode, interleaved, GPU idle; wall ms a frame).
- serial: the main net's frame, then GSC's, on one thread. That is the GPU work the two-process graph does a frame.
- combined: both released together on the same frame, two streams. The frame ends when both are done.

| GSC net | SMs | main alone p50 | GSC alone p50 | serial p50 / p90 | combined p50 / p90 | combined / serial | main net done in combined p50 / p90 |
|---|---|---|---|---|---|---|---|
| E2 L | 8 (green) | 6.27 | 9.53 | 16.07 / 17.78 | 12.56 / 14.20 | 0.78 | 8.49 / 9.68 |
| E2 L, repeat | 8 (green) | 6.24 | 9.45 | 16.01 / 17.73 | 12.69 / 14.44 | 0.79 | 8.50 / 9.74 |
| E2 L | 76 (all) | 4.41 | 7.24 | 12.64 / 14.32 | 8.61 / 10.57 | 0.68 | 5.69 / 6.94 |
| HWLD trained | 8 (green) | 6.31 | 9.02 | 15.60 / 16.88 | 11.36 / 12.62 | 0.73 | 7.62 / 8.30 |
| HWLD trained | 76 (all) | 4.78 | 8.27 | 13.77 / 15.30 | 9.13 / 10.88 | 0.66 | 5.40 / 6.59 |
| HWLD random weights | 8 (green) | 6.25 | 5.18 | 11.68 / 12.34 | 7.84 / 8.80 | 0.67 | 7.54 / 8.56 |
| HWLD random weights | 76 (all) | 5.21 | 5.28 | 10.73 / 11.84 | 5.93 / 7.73 | 0.55 | 5.74 / 7.27 |

- At 8 SMs the one-process form hides 3.4 ms of E2 L's 9.5 ms (-21 %) and 4.2 ms of trained HWLD's 9.0 ms (-27 %).
- The random-weights HWLD understates GSC: its cells give the solver almost nothing to solve (5.2 against 9.0 ms trained).
- **The main net is slower in the combined form**: 6.3 -> 8.5 ms p50 with E2 L at 8 SMs, 6.3 -> 7.6 ms with HWLD. The high stream
  priority orders the queue; it does not preempt GSC's blocks already on the SMs. So the main net's own latency rises 1.3-2.2 ms
  against running alone.
- The two-process graph does not give the main net the GPU alone either. `mode_probe` (the live pipeline at 30 Hz: the main net's
  loop, GSC's worker + chainer; 450 frames) measured each form; with `--gsc-green-sms 8` each of the two processes gets its own
  context on the same 8 SMs, time-sliced:

| GSC net | SMs | form | main processing ms p50 / p90 / p99 | GSC latency ms p50 / p90 / p99 |
|---|---|---|---|---|
| E2 L | 8 | two processes | 9.40 / 12.82 / 15.05 | 44.6 / 57.2 / 61.3 |
| E2 L | 8 | one process | 9.26 / 11.50 / 15.00 | 44.1 / 56.6 / 60.5 |
| E2 L | 76 | two processes | 8.19 / 13.25 / 15.86 | 46.9 / 61.7 / 67.1 |
| E2 L | 76 | one process | 8.24 / 10.70 / 15.73 | 51.1 / 65.3 / 75.7 |
| HWLD trained | 8 | two processes | 10.23 / 13.26 / 16.50 | 40.7 / 55.2 / 58.4 |
| HWLD trained | 8 | one process | 10.29 / 12.34 / 14.92 | 44.1 / 54.4 / 57.2 |

- Both forms keep up at 30 Hz on the laptop (450 / 450 main frames, GSC 29.9 Hz). The main net's latency is the same in both
  forms at p50 and lower at p90 in one process. The laptop has GPU to spare at 30 Hz, so the per-frame saving does not show here.

**Against the fourth pass's "one process (d)".** That test (all SMs, one context, the main net back to back while GSC ran) hid
nothing and slowed the main net by 21 %. The same-frame form here hides 21-27 % of the frame's GPU work at 8 SMs and 32-34 % on the
full GPU, and still slows the main net (+1.3-2.2 ms).

**Not measured.** A green context limits the SMs, not the clock (laptop 1.4-2.0 GHz against the Orin's 408 MHz at 25 W) or the
memory bandwidth, and the laptop is sm_89. The Orin's overlap can differ; the Orin was not available.

## Seventh pass (2026-11-11): E2 L INT8 by quantization-aware training (QAT)

Tools: `tools/amodal_corners/gsc/qat/` (qat_model / qat_train / qat_export / qat_cmp / qat_eval.sh / qat_time.sh / run_qat.sh). Outputs:
`~/gscrt/qat/` (WSL). No 0185, gate-9, bar-log or real-val data in training or calibration (small_train's guards).

**Scheme.** What TensorRT 10.3's explicit quantization builds from `int8_qdq.py`'s graph:
- Conv inputs per tensor, symmetric int8 (zero point 0), one scale per tensor shared by its convs. Scales start at the 99.99
  percentile of |x| on 256 training canvases and are learnt (LSQ, log scale, straight-through round).
- Weights per output channel, max |w| / 127. BatchNorm frozen (eval) and folded at export; per-channel max-abs codes are the same
  before and after the fold, so the trained weights are the engine's.
- Kept FP16: the stem conv (Focus, on the raw picture) and the 1x1 output head (the regression maps; PTQ broke them).
- Training: E2 L's weights, small_train's data and losses (GT + KD from the FP32 E2 L + the b4 feature MSE), AdamW 2e-5 trunk /
  4e-5 decoder / 5e-4 log scales, cosine, EMA, best by sim + real val loss.

**The Q/DQ placement decides the speed.**
- (a) Q/DQ on conv inputs only (int8_qdq's placement), QAT run A (6000 steps, 75 min): no faster.
  - 8 SMs 3.674 ms against E2 L FP16 3.684. TensorRT leaves the residual and FPN adds outside the INT8 convs.
  - About 30 FP32 conv outputs and 30 reformats come back in; 152 layers against 129.
- (b) `--resq`: both inputs of all 18 adds also through Q/DQ. A side that a conv already quantizes shares that conv's quantizer.
  - TensorRT then fuses the adds into the INT8 convs: 114 layers, 60 convs with INT8 input. 8 SMs 2.863 ms (x0.777).
  - QAT run B: 3000 steps (45 min) from run A's best, with only the 22 new quantizers calibrated.
- The depthwise convs in FP16 (`--keep nodw`) are slower: 4.52 ms.
- Trunk-only INT8 ((b) of the second pass) is no faster: 3.76 ms.

**Run B (qb), the chosen engine** (`~/gscrt/qat/eval_qb/qb.int8.engine`, E2 L's input / output names and shapes):

| check | E2 L FP16 | qb INT8 |
|---|---|---|
| laptop all SMs / 8 SMs, ms | 1.166 / 3.687 | 1.029 / 2.863 |
| Orin 25 W predicted (E2 L's 10.1 / 13.2 x the 8-SM ratio) | 10.1 / 13.2 | 7.8 / 10.2 |
| val loss sim + real (fake quant) | -10.80 | -11.09 |
| bar line 3 SUM wrong sb (ml_gsc / v3_gsc) | 15 / 35 | 14 / 34 (pass) |
| bar line 4 SUM valid GSC (ml_gsc / v3_gsc) | 304 / 93 | 301 / 88 (**fail**; ml_gsc 0200 108 vs 109, 0135 94 vs 96; v3_gsc 0200 32 vs 33, 0135 56 vs 60; 0127 equal) |
| bar lines 1-2 | pass | pass |
| sim blur 5-15 ms held out, correct / wrong (far > 0.3 m) | 6727 / 784 (278) | 6741 / 782 (280), pass |
| 0185 live (once, read-only), valid GSC / invalid / worst gap (n > 0.25 s) | 380 / 14 / 1.634 (5) | 381 / 14 / 1.668 (5) |

- The engine differs from E2 L FP16 by a median 13.6 mm in xy on E2 L's gate cells (qat_cmp, non-test canvases), and from its own
  fake-quant torch net by 8.9 mm. QAT moves the net (better val loss) and does not reproduce E2 L row for row.
- Verdict: **NO-GO on the strict bar.** Line 4 misses by 3 (ml_gsc) and 5 (v3_gsc) valid rows; the wrong rows drop.
- The INT8 speed-up on the Orin's sm_87 is not measured. The laptop is sm_89, and its INT8 / FP16 ratio may differ.

## The published centre covariance: the amodal registration term (2026-11-20)

With the gap-fill labels on 0135 / 0200, GSC rows 0.06-0.23 m off fell outside their own 99 % ellipse. All 9 such rows (of 525
published GSC rows against labels v2 + anchors + gap-fill labels on 0127 / 0135 / 0200; gate 9 and 0185 out) are gates over 4.8 m
cut by the picture's edge (2 outer corners in view, 30-45 deg oblique), off ALONG THE CUT, outward (2.4 px median, 5-6.5 px p90 at
640 px, against the claimed 1.1-1.3 px); full views claim 0.5 px and are off 0.3 px. The old v2 labels and the anchors show the same
outward error on the cut views they have, so it is GSC's. Root cause: the covariance (c kappa s2 H^-1) carries the cells' noise only;
the error of a cut gate is mostly WHERE on the gate the visible cells are, one shift common to all of them, which moves the solved gate
by exactly that shift, leaves no residual and no autocorrelation, and so is in neither s2 nor c; c / kappa were fitted per range band
on full views. Fix (native/gsc/gsc_reg.hpp, in Ev before every cut): the centre carries
`s^2 (I - n n^T)` in the gate's plane, `s = 0.5 f_out r^2 / f` (f_out the fraction of the outer outline, from the hypothesis' own pose,
outside the picture). The estimates do not change; on 6 of 4652 pictures a far (13-21 m) row changes k or is dropped (G_SIG_MAX). Cost about 2 us a hypothesis on the
laptop (well under 0.1 ms a frame on the Orin).

Held-out real logs, qb INT8 live form, both modes, window to the last gate pass, gap-fill labels (before -> after): wrong rows
ml_gsc 10 -> 5 (all 5 GSC out-of-99 rows gone; the 5 left are main-net rows over 0.3 m), v3_gsc 32 -> 31; GSC valid fixes ml_gsc
393 -> 397, v3_gsc 131 -> 131; GSC rows outside their own 99 % ellipse 9 -> 0 of 525; fused error unchanged (<= 0.3 mm). The bulk
is still too WIDE (median NEES 0.2-0.3 of the chi2 median; c / kappa per band): not changed here, because kappa also sets the
decision layer's cuts. The fusion adds partial_floor_m 0.05 to every GSC row, which hid the tight tail in the filter (with it no row
was outside 99 % even before); the honest row covariance is what lets that floor come down.
