# A light ML main net for ml_gsc at 30 fps, Orin 25 W: design (2026-11-23; nothing trained)

Neel, 2026-11-23: "try to train an ml net that will comfortably fit within 30 fps." This note is the design, the timing evidence
and the recipe for whoever trains it. Nothing here is trained. No deployed default and nothing under `models/` is changed.
**Update:** since 2026-11-23 L0 + stage D, `sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu` (the deployed weights rewritten
exactly, the DCC on the CPU), is the deployed main net (`models/learned/`, manifest `models-2026-12-08`).
Branch `work/lightnet-2026-11-23`.

## The answer in brief

- **Design L: the deployed net with kernels removed, not channels.** Same RTMO head with the DCC, same widths at stride 16 and 32,
  same engine I/O, same C++ node. Removed: the Focus stem's slices, the grouped pose convs, the AIFI layer, the neck's stride-8
  level, and two of three blocks in backbone stages 2 and 3.
- **Main net alone, predicted at 25 W (8-SM time x 3.6-4.9):**

  | net | 8 SMs ms | Orin 25 W central / pessimistic | needs |
  |---|---|---|---|
  | deployed top-64 | 4.23 | 15.2 / 20.7 | - |
  | L0 (exact rewrite of the deployed weights) | 4.05 with the deployed weights (3.81 random) | 14.6 / 19.8 | no training |
  | L1 | 2.85 | 10.3 / 14.0 | distillation |
  | **L2 (primary)** | **2.63** | **9.5 / 12.9** | distillation |
  | L2, DCC on the CPU (stage D) | 1.90 | 6.8 / 9.3 | + a C++ decode change |
  | L2, stage D, INT8 QAT (x0.78 assumed from GSC's) | 1.48 | 5.3 / 7.3 | + QAT; the factor is not measured for this net |

- **Whole chain** (main + GSC net qb INT8 7.8 / 10.2 + GSC solver 9.5 / 13.2; no credit for overlap):

  | main net | chain central / pessimistic | against 33.3 ms |
  |---|---|---|
  | deployed | 32.5 / 44.1 | misses pessimistic |
  | L0 (4.05) | 31.9 / 43.2 | misses pessimistic |
  | L2 | 26.8 / 36.3 | misses pessimistic by 3 |
  | L2 + stage D | 24.1 / 32.7 | at the line (33.4 with the trained-weight allowance below) |
  | L2 + stage D + INT8 | 22.6 / 30.7 | fits, 2-2.6 ms spare |

- **The L1 / L2 rows are random-weight timings, and trained engines have run slower than their random twins**: L0 with the deployed
  weights 4.05 against 3.81 ms (+6 %), Q2bA +7 %, Q2 +3-5 %. With 7 % added, L2 is 2.81 ms (10.1 / 13.8), L2 + stage D 2.03 ms
  (7.3 / 10.0) and the chain 24.6 / 33.4 (at the line), 23.0 / 31.2 with INT8. So **stage D alone is not a safe fit of the
  pessimistic case; stage D + INT8 is, by about 2 ms.**
- **The 27 ms pessimistic target cannot come from the main net.** GSC's net and solver are 23.4 ms pessimistic on their own, so the
  main net would have to run in 3.6 ms pessimistic (0.73 ms at 8 SMs). No instance detector timed here or in the earlier probe is
  near that (a bare U-Net with no head was 1.0 ms). What L buys is: the chain at 22.6-24.6 ms central, and at 30.7-33.4 ms pessimistic
  (inside 33.3 only with stage D and INT8). Getting to 27 pessimistic needs the GSC side as well (its solver is 13.2 of the 23.4), or credit
  for the one-process overlap (measured 21-27 % of the serial frame at 8 SMs, `gsc-realtime.md` sixth pass; the pessimistic case
  takes none).
- **Why it should keep the accuracy where Q2bA lost it:** Q2bA halved every width and replaced the DCC with direct regression.
  Its validation corner error was 1.70 px against the deployed net's 0.92 px, and its error on frames both nets got right had twice
  the p90 (0.132 against 0.068 m on 0185). L keeps the DCC and every stride-16 / 32 width, and starts from the deployed weights
  (L2: 369 of 376 tensors copied unchanged, 7 rewritten exactly). That is an argument, not a result: only the go / no-go below
  decides.

## Where the deployed net's time goes at 8 SMs

Per-layer profile of the deployed top-64 FP16 engine in an 8-SM green context (the profiler adds about 28 %; shares are what matter):

| part | TensorRT layers | share |
|---|---|---|
| DCC + top-K + decode (per-anchor pose head) | 38 | 24 % |
| neck convs (FPN / PAN over strides 8, 16, 32) | 50 | 20 % |
| pose towers (2 levels x 3 grouped 3x3 convs + 1) | 12 | 15 % |
| backbone stages 1-4 | 51 | 23 % |
| stem (Focus: 8 slices, 3 copies, 1 conv) | 13 | 7 % |
| AIFI encoder layer | 17 | 5.5 % |
| cls towers and output convs | 15 | 5 % |

Findings that set the design:
- **The Focus stem is 13 layers for one conv's work.** Slicing the picture into four and running a 3x3 conv is the same function
  as one 6x6 stride-2 conv. The rewrite is exact.
- **The grouped pose convs are slow kernels.** 0.10-0.13 ms each, the same at 12 x 20 as at 24 x 40. A dense 3x3 conv with the
  grouped weights (zeros elsewhere) is the same function and takes 0.02-0.05 ms.
- **The neck's stride-8 level feeds nothing but the neck.** The head reads strides 16 and 32. The stride-8 FPN block, its
  lateral, its input projection and the downsample back are about 11 % of the time.
- **The DCC block is latency-bound, not work-bound.** K 32 in place of 64 changes nothing (2.69 against 2.63 ms). It is 37 small
  kernels; the only way to make it cheaper is to not run it on the GPU (stage D).

## Design L

Input `input` (1, 3, 384, 640), BGR 0..255, as today. Outputs as today's top-64 graph: `scores` (1, 64), `bboxes` (1, 64, 4),
`kpts` (1, 64, 8, 2), `kpt_scores` (1, 64, 8), `anchor_idx` (1, 64). 1200 anchors (960 at stride 16, 240 at stride 32), same
order. `ml_detector_node`, `ml_gsc_node`, `net_decode.cpp`, `NetStage` and fusion are untouched.

Code: `tools/learned/light/light_model.py` (`student_cfg`, `init_from_teacher`, `selftest`). Variants are cumulative.

| variant | change from the deployed net | function at start | 8 SMs ms | parameters |
|---|---|---|---|---|
| l0 | stem as one 6x6 stride-2 conv; pose towers dense | identical (max head-output difference 4e-5 in FP32) | 3.81 | 7.11 M |
| l1 | l0 + no AIFI + neck over strides 16 / 32 only | changed: needs training | 2.85 | 5.20 M |
| **l2** | l1 + one block in every backbone stage (deployed: 1, 3, 3, 1) | changed | 2.63 | 4.97 M |
| l3 (backup) | l2 + stride-2 / 4 / 8 stages at 16 / 32 / 64 channels (deployed 24 / 48 / 96) | changed | 2.40 | - |

The deployed net has 6.60 M parameters and 4.23 ms (its random-weight twin P0: 4.40 ms).

### L2 layer table (inference form; BN folded; activation Swish unless noted)

| # | block | output | stride | layers |
|---|---|---|---|---|
| 1 | stem: conv 6x6 s2 p2, 3 -> 24 | 24 x 192 x 320 | 2 | 1 |
| 2 | stage1: conv 3x3 s2 24 -> 48; CSPLayer(48, 1 bottleneck, identity) | 48 x 96 x 160 | 4 | as deployed |
| 3 | stage2: conv 3x3 s2 48 -> 96; CSPLayer(96, **1** bottleneck) | 96 x 48 x 80 | 8 | deployed has 3 bottlenecks |
| 4 | stage3: conv 3x3 s2 96 -> 192; CSPLayer(192, **1** bottleneck) | 192 x 24 x 40 | 16 | deployed has 3 |
| 5 | stage4: conv 3x3 s2 192 -> 384; SPP (5, 9, 13); CSPLayer(384, 1 bottleneck, no identity) | 384 x 12 x 20 | 32 | as deployed |
| 6 | neck input_proj: 1x1 192 -> 256 + BN (from 4); 1x1 384 -> 256 + BN (from 5) | 256 | 16, 32 | deployed also projects stride 8 |
| 7 | lateral 1x1 256 -> 256 on stride 32; nearest x2; concat with stride 16; CSPRepLayer(512 -> 256, 1 RepVGG block) | 256 x 24 x 40 | 16 | the deployed net's first FPN step |
| 8 | downsample 3x3 s2 256 -> 256; concat with the lateral; CSPRepLayer(512 -> 256) | 256 x 12 x 20 | 32 | the deployed net's second PAN step |
| 9 | projector: 1x1 256 -> 192 + BN, no activation, a level | 192 | 16, 32 | as deployed |
| 10 | head, a level: the 192 channels split 96 (score) / 96 (pose) | | | as deployed |
| 11 | cls tower: 2 x conv 3x3 96 -> 96; out_cls 1x1 -> 1 | 1 | | as deployed |
| 12 | pose tower: conv 3x3 96 -> 104; 3 x **dense** conv 3x3 104 -> 104; out_bbox 1x1 -> 4; out_kpt_vis 1x1 -> 8; out_pose 1x1 -> 192 | 4, 8, 192 | | deployed: 8 groups |
| 13 | top-64 by score (ascending anchor order); DCC on the 64 (pose_to_kpts 192 -> 8 x 128, GAU s 128, bins 192 / 256, x_fc / y_fc) | the outputs | | as deployed (`topk_head.py`) |

Not in L: the AIFI layer; the stride-8 neck level (input_proj.0, lateral_convs.1, fpn_blocks.1, downsample_convs.0, pan_blocks.0
of the deployed net). The stride-16 output is the FPN block's output directly.

l1 is the same table with 3 bottlenecks in rows 3 and 4. 129 TensorRT layers for L2 against 196.

### The start from the deployed weights (`init_from_teacher`)

- Stem: `focus_to_conv6` (exact). Pose towers: `group_to_dense` (exact). `python tools/learned/light/light_model.py` checks both
  against the modules they replace.
- Neck: student `input_proj.0 / .1` = the deployed `.1 / .2`; `lateral_convs.0`, `fpn_blocks.0` = the same; `downsample_convs.0`,
  `pan_blocks.0` = the deployed `.1`; projector the same.
- Backbone: every tensor of the same name (l2: the first bottleneck of each stage; the CSP final conv keeps its shape because the
  bottlenecks do not change the concat width).
- Head and DCC: copied unchanged.
- Checked on `epoch_1.pth` (CPU): l0 507 exact + 7 rewritten, 0 fresh, outputs equal; l1 417 + 7, 0 fresh; l2 369 + 7, 0 fresh.
  l1 / l2 neck outputs differ from the deployed net's by about 100 % at the start (the stride-8 path and AIFI are gone), so they
  are a warm start, not a working net.

## Timing evidence (2026-11-23)

Method of `main-net-architecture-probe.md`: random weights with every bias and BN statistic distinct, today's export path
(`export_head_size.py --topk 64`), `onboard/net_engine.py build --precision fp16 --decode rtmo_head`, laptop RTX 4090, TensorRT
10.3, 50 warm-up + 200 runs between CUDA events, 3 rounds, GPU idle, median. "8 SMs" is a CUDA green context of 8 of the 76 SMs.
Orin 25 W = 8-SM ms x 3.6 (central) to 4.9 (pessimistic).

| engine | layers | all SMs ms | 8 SMs ms | Orin 25 W |
|---|---|---|---|---|
| deployed top-64 (trained) | 196 | 2.12 | 4.23 | 15.2 / 20.7 |
| P0, the deployed architecture, random weights | 193 | 2.07 | 4.40 | 15.8 / 21.6 |
| L0 | - | 1.52 | 3.81 | 13.7 / 18.7 |
| L0 with the deployed weights (the same function: corners within 0.005 px of the deployed ONNX on the check frames) | - | - | 4.05 | 14.6 / 19.8 |
| L1 | - | 1.17 | 2.85 | 10.3 / 14.0 |
| L2 | 129 | 1.07 | 2.63 | 9.5 / 12.9 |
| L3 | - | 1.03 | 2.40 | 8.6 / 11.8 |
| L2 with K 32 | - | 1.15-1.5 | 2.69 | no gain |
| L0, convs only (no top-K, DCC, decode) | - | - | 3.08 | 11.1 / 15.1 |
| L1, convs only | - | - | 2.11 | 7.6 / 10.3 |
| L2, convs only | - | - | 1.90 | 6.8 / 9.3 |
| L3, convs only | - | - | 1.65 | 5.9 / 8.1 |

- The convs-only rows are one round (rounds 2 and 3 were disturbed by another job on the GPU; their minima agree with round 1 to
  0.03 ms).
- For reference, the rejected Q2bA: 1.95 ms at 8 SMs with its regression head in the graph.
- The chain's other parts are taken as documented: GSC net qb INT8 7.8 / 10.2 ms (`gsc-realtime.md`, seventh pass), GSC solver
  9.5 / 13.2 ms (`perception-60fps-25w.md`, lever 3 fourth cut, default build). **The two nets are not on the same basis**: the GSC
  figure is the YOLOv8s anchor scaled by its 8-SM ratio; its 8-SM time x 3.6-4.9 would be 10.3 / 14.0 and every chain figure here
  2.5 / 3.8 ms higher. No board is available to settle it.
- Engines and logs: WSL `~/gscrt/light/` (scratch, not for deployment).

## Stage D (optional, exact, a node change): the DCC on the CPU for the NMS survivors only

- Today the engine runs the DCC on 64 anchors, and the C++ decode then keeps at most 6 after the score cut and the box NMS
  (`net_decode.cpp`; the NMS reads boxes, not corners). The DCC is 0.73 ms of L2's 2.63 ms at 8 SMs (3.5 ms pessimistic on the
  Orin) and does not shrink with K.
- Stage D: the engine ends at the head's convs and outputs `cls` (1, 1200, 1), `bbox` (1, 1200, 4), `vis` (1, 1200, 8), `pose`
  (1, 1200, 192). The C++ decode does the sigmoid, the box decode, the score cut and the NMS as now, then runs the DCC in FP32 for
  the survivors: `pose_to_kpts` (Linear 192 -> 1024 + BN), the GAU over the 8 keypoint tokens, the sine encoding of the 192 / 256
  bins scaled by the anchor's box, `x_fc` / `y_fc`, the two 8 x bins products, softmax, expectation. Weights from a sidecar file
  written at export.
- Same weights, same arithmetic at higher precision, so no accuracy question: a parity test against the in-graph engine (corners
  within 0.05 px on non-test frames) is the acceptance.
- Cost on the CPU: mmpose's own `dcc.forward_test` in torch, one laptop thread, is 0.5-0.6 ms an instance (3.0-3.7 ms for 6). On
  the Orin (x 2.3-3) that is 1.2-1.9 ms an instance on one A78 core; 6 instances in parallel threads or 7-11 ms serial. Most frames
  have 1-2. The bin encodings (448 bins x a 128 x 128 Linear an instance) are most of it; a plain C++ port should beat torch's
  eager overhead.
- It applies to the deployed net as well (4.23 -> about 3.5 ms at 8 SMs) and does not depend on any retrain.
- Not part of "keep the I/O": it is a second step, after L2 is accepted with today's I/O.

### Stage D as built (2026-11-23, commit on work/lightnet-2026-11-23; not deployed)

- **Graph** (`export_head_size.py --topk 64 --dcc-cpu`): the top-K form, not all 1200 rows: scores (1, 64), bboxes (1, 64, 4),
  kpt_scores (1, 64, 8), pose (1, 64, 192), anchor_idx (1, 64), made by the same TopK / sort / Gather nodes as `topk_head.py`, so the
  decode's input is the deployed top-64 graph's row for row (ORT: scores, boxes and visibilities bit-identical, same anchors on all 28
  check frames) and the engine copies 64 x 205 floats instead of 1200 x 205. Beside it `X.onnx.dcc` (the DCC in its switch_to_deploy
  form, 1.4 MB: `tools/learned/export/dcc_cpu.py`, format in `native/gate_net/dcc_cpu.hpp`) and `X.onnx.json` (`decoder: rtmo_dcc_cpu`).
  Works for the deployed net and the light nets (`--register-module light_model.py`; goB_l0 checked). The rebuilt top-64 ONNX of the
  deployed checkpoint is byte-identical to the deployed one (sha256 a7ae8de2).
- **C++** (`native/gate_net/dcc_cpu.cpp`, decode `rtmo_dcc_cpu` in `net_decode.cpp`): `select_rows` is `decode_head`'s selection
  unchanged (score cut, stable sort, NMS in double, cap); the DCC then runs in float32 on the kept rows, batched (the shared-weight
  products take every survivor's rows in one pass), with an optional fixed pool. Two exact reorderings: the bin encodings' Linear is
  folded into the keypoint features ((x' W) . spe + x' . b), and the bins' sin / cos come from an angle-addition recurrence in double
  plus a Taylor rotation by each bin's offset from a straight line (the graph's float32 linspace is up to 7.5e-5 off linear: 0.04 px
  at a 560 px box if ignored, which the first version did).
- **Selection**: by the engine. `ml_setup.hpp driver_config` switches the bundle's `rtmo_head` to `rtmo_dcc_cpu` when the engine's
  sidecar says `decoder: rtmo_dcc_cpu`, loads `<engine>.dcc` (`net_engine.py build` copies it) and refuses weights written for another
  ONNX (the sidecar's `onnx_sha256`). Threads: `net_dcc_threads` (ml_detector_node, default 3: the frame's thread + 2 pool threads; not
  a bundle parameter, the corners are bit-identical for any count) / `ml_detector_run --dcc-threads`. Every other engine: unchanged.
- **Parity** (bilbo 0044, never a bar log or 0185):
  - ORT FP32, 338 frames, 848 instances (score_min 0.5, NMS 0.65, cap 6): instance counts equal on every frame, scores and boxes
    identical, corners C++ vs in-graph DCC max 4.0e-4 px (p99 1.5e-4) canvas; the numpy float64 reference vs in-graph 2.2e-4. goB_l0:
    max 1.4e-3 px.
  - TensorRT, through ml_detector_run (3000 frames): FP32 engines (top-64 in-graph vs stage D): counts equal on all 3000, scores
    identical, corners max 7.3e-4 tap px. FP16 engines (the deployed engine vs stage D): the deployed engine's own FP16 DCC is the
    larger error: against the FP32 engine its corners are 0.096 tap px off at the median (58885 corners >= 0.05 px), stage D's
    0.0086 (7277); 8-9 of 3000 frames change instance count in either FP16 engine (FP16 noise in the score / box convs).
  - Bar replay (bar.sh, ml_detector_run built from this branch in `~/gscrt/light/rosD`): the deployed top-64 engine gives mlgsc invalid
    12 / wrong 14 / valid 301, the reference exactly (so the build changes nothing). FP32 engines, in-graph vs stage D: every one of
    5052 frames the same instance and row counts and verdicts, positions within 7e-5 m, scored rows identical (13 / 15 / 304 both).
    FP16 stage-D engine: 13 / 15 / 300 against the deployed FP16 engine's 12 / 14 / 301, rows 5.6 mm apart at the median: FP16 build
    noise (the K-128 rebuilds spread 297-304), not the CPU DCC, which the FP32 pair shows to be exact.
- **CPU cost** (laptop i9-13950HX, WSL, `test_dcc_cpu bench`, x86-64 baseline SSE build, GPU / CPU idle): 0.205 ms an instance on one
  thread; a frame of 1 / 2 / 6 survivors 0.21 / 0.42 / 1.20 ms serial, 0.21 / 0.28 / 0.59 ms on 3 threads, 0.21 / 0.28 / 0.32 on 6.
  Orin A78 at x 2.3-3 (x 4 if the 25 W clocks are the binding term): 0.47-0.62 (0.82) ms an instance; worst frame (6) 2.8-3.6 (4.8) ms
  serial, 1.4-1.8 (2.4) ms on 3 threads; typical (1-2) 0.5-0.85 ms on 3 threads. Under the training jobs' load the laptop medians were
  1.5-2x these.
- **Critical path**: yes. `LearnedFrameDriver::infer` runs the decode on the frame's thread between TensorRT and NetStage (ml_detector_node,
  ml_vision_node, ml_gsc_node's main-net branch), so the DCC adds to capture -> fused. Hence the pool (default 3 threads, survivors split
  in contiguous chunks), not a bound on the survivors (the cap stays max_inst 6). Against the GPU it removes (about 0.7 ms at 8 SMs, x
  3.6-4.9 = 2.5-3.4 ms at 25 W): a net gain of ~2-3 ms on a typical frame and ~0.7-2 ms on a 6-survivor frame at 3 threads; serial it
  would be break-even or a loss on a 6-survivor frame. The pool's 2 threads share the Orin's cores with GSC's solver threads.
- Not done: the 8-SM GPU time of the stage-D engine (the GPU was shared), any Orin measurement; launch / run-file plumbing of
  `net_dcc_threads` (a node parameter only).
- Engines (WSL, scratch): `~/gscrt/light/stageD/dep/sim90_exposure_wide_epoch_1_head_only.top64.dcccpu.fp16.engine` (+ `.dcc`, `.json`),
  the FP32 pair `...top64.dcccpu.fp32.engine` / `...top64.ref.fp32.engine`, goB_l0's `~/gscrt/light/stageD/goB_l0/goB_l0.top64.dcccpu.fp16.engine`.

## Training recipe: today's recipe, with these changes

The deployed recipe is `~/rtmo_runs/sim90_exposure_wide/sim90_exposure_wide.py` (WSL): sim90 `~/sim90_work/labels_dec/train.json`
and the two other sim sets in its `train_dataloader`, real `~/sim90_work/labels_dec/real_train.json`, exposures wide and
weighted to 5-15 ms, backward gates positive, hidden corners kept. It stays as it is. The trainer to start from is
`tools/learned/q2/q2_train.py` (distillation from the frozen deployed net, EMA, plateau rule) with `joint_common.py`
(`tools/amodal_corners/gsc/shtrunk/`: the config loader, the loaders, `eval_main`). Copy it to `tools/learned/light/light_train.py`
and change only:

1. **Data.** `J.load_cfg(nobar=True)`: the real json without 0127 / 0135 / 0200 / 0185 / 0194 / 0130
   (`~/gscrt/joint/real_train_nobar.json`). Keep the per-batch banned-session guard.
2. **Student.** `MODELS.build(light_model.student_cfg(cfg.model, variant))`, then `light_model.init_from_teacher(det,
   teacher.state_dict(), variant)`. Do not call `head_module.init_weights()` (the head is the teacher's). `--variant l0 | l1 | l2`.
3. **Label loss.** `det.head.loss(...)` as in q2_train: it is now RTMOHead's own (VariFocal, IoU, OKS, the DCC's MLE, visibility),
   the config's weights unchanged.
4. **Distillation, same anchors as the teacher** (both have the 1200 anchors; `teacher_targets` with two levels already returns
   `score`, `sel`, `box`, `kpts`, `vis`, `w`):
   - score: BCE(sigmoid(cls_s), sigmoid(cls_t)) on every anchor, weight 2.0. RTMO's score is the cls sigmoid alone (no objectness).
   - corners: on anchors with teacher score >= 0.3, L1 between the student's DCC expectation (`det.head.dcc.forward_test` on its
     own pose vector and its own decoded box, in FP32) and the teacher's, divided by max(1, sqrt(teacher box area) / 16), weighted
     by the teacher score, weight 2.0.
   - box L1 / 32, weight 0.5; visibility BCE, weight 1.0: as q2_train.
   - features: MSE(student neck output, teacher neck output) / var, both levels, weight 1.0. Same 192 channels, so no adapter.
5. **Optimiser.** AdamW, weight decay 0.05, betas (0.9, 0.999), gradient clip 10. Learning rates lower than Q2's, because the net
   starts trained: backbone and head 1e-4, neck 3e-4, warm-up 500 steps, batch 32, bf16 autocast for the trunk and FP32 for the
   head (as q2_train). EMA momentum 0.0002.
6. **Schedule.** `--const-until-plateau` (constant rate until the best validation AP gains less than 0.005 over 3 evaluations, then
   a cosine cooldown of 15 % of the steps, at least 2000), `--eval-every 1000`, cap 20 000 steps. Q2bA took 23 000 steps in 5.7 h at
   about 0.9 s a step; L should plateau sooner.
7. **Checkpoint choice.** The best EMA validation AP on the config's own val split (bilbo 0044, real, in no training list). Record
   `kp_err_kp_med_px` with it. Chosen before any bar log or 0185 is scored.

Launch as `tools/learned/q2/run_q2.sh` does (a restart loop on `--resume`, `ulimit -n 65536`, `pyrun.py --path` for the sim90
sources, `--expandable-segments`; no environment variable). Python `~/miniconda3/envs/rtmo/bin/python` in WSL; outputs under
`~/gscrt/light/run_<variant>/`, never `models/`.

### The control arm

`--variant l0` through the same trainer: same data, steps, rates, losses. l0 starts as the deployed net exactly, so whatever it
loses or gains on the bar logs is the recipe's and the data's doing (no bar-log frames), not the architecture's. L is judged
against that arm, and both are shown against the deployed net (whose bar-log scores are not held out).

### INT8 QAT (after the FP16 net passes; only if the timing says it pays)

- Time first, random weights: the Q/DQ graph with GSC's `--resq` placement (Q/DQ on every conv input and on both inputs of every
  add; `tools/amodal_corners/gsc/qat/qat_model.py`, `qat_export.py`). Conv inputs only gave GSC nothing; with the adds it gave
  x0.777 at 8 SMs. If L2 gets less than x0.9, stop here.
- Kept FP16: the stem conv, the four 1x1 output convs of each level, the DCC.
- Recipe as GSC's seventh pass: BN frozen, scales from the 99.99 percentile on 256 non-test canvases then learnt (LSQ), per-channel
  weight scales, AdamW 2e-5, 3000-6000 steps, losses of step 3-4 above with the FP L net as the teacher.
- Judged like the FP net, against the FP L net.

## Go / no-go (cheap, before the full run)

Three short runs, 3000 steps each (about 45 min each): `l0` (control), `l1`, `l2`. Same seed, same data order.

A variant goes forward if, on the non-test validation and sim only:
1. val AP (bilbo 0044) within 0.0193 of the control's (the AP's block-bootstrap half-width, `~/gscrt/joint/noise.json`; the
   deployed net is 0.917);
2. `kp_err_kp_med_px` no more than 1.15 x the control's (deployed 0.92 px; Q2bA ended at 1.70);
3. held-out sim blur frames at 5-15 ms (`tools/learned/q2/q2_eval_sim.py`'s set, `~/racenear/race_eval_coco.json`): accurate frames
   no fewer than the control's minus 10 (deployed 1057 of 1592; Q2bA 1013), wrong frames no more, and the median error on frames
   both get right no more than 10 % above the control's (deployed 0.097 m; Q2bA 0.129).

Take l2 if it passes, else l1. If l1 fails on 2 or 3 while passing 1, the stride-8 detail is what was lost: add one 3x3 stride-2
conv from the backbone's stride-8 map into the stride-16 neck input (2 layers, about 0.05 ms) and repeat. If nothing passes,
report the numbers; do not fall back to a width cut.

## Final evaluation (the full run's chosen checkpoint, and the control's)

Export: `light_prep.py`-style config + the checkpoint's EMA `state_dict` through `export_head_size.py --register-module
tools/learned/light/light_model.py --topk 64` (sidecar: label_pixel_convention pixel-centre, as the training labels), FP16 engine.

1. **Bar logs, C++ path** (`tools/learned/export/cheap_variants/bar.sh TAG ENGINE`: `ml_detector_run` on frodo 0200, gollum 0135,
   gollum 0127, the frame policy against today's GSC rows). Held out for L and for the control. Lines 1-4 against the control
   within the rebuild noise (the same weights spread by 3 invalid / wrong rows and 7 valid rows between engine builds,
   `cheap_variants/RESULTS.md`): worst gap and gaps over 0.25 s not worse, wrong rows not more, valid rows not fewer.
2. **Location gain per frame** against the control and against the deployed net (`tools/replay/ml_cpp_rows.py diff`, the
   `location_gain` scorers): new accurate fixes, losses, accuracy on frames both get right, by range band. Losses in the 0-3 m and
   3-6 m bands are where Q2 and Q2bA failed; show those bands.
3. **Sim blur, 5-15 ms**, as in the go / no-go, on the final checkpoint.
4. **What the filter receives:** the ml_gsc chain replay on the three bar logs (the main rows of 1 with GSC): wrong rows into the
   fusion, worst valid gap, gaps over 0.25 s, fused median / p90.
5. **0185, once, read-only, last** (`tools/learned/q2/q2_deploy_eval.sh CKPT OUT s185` is the pattern: `ml_detector_run` with the
   new engine and with the deployed one, then `~/gscrt/s185/loc185.py`). Flown tilt +1.31 deg: check the bundle and the scorer use
   it, not the file's -2.20. The deployed net's line is 1368 accurate, 207 wrong of 1947 labelled frames. Never used to pick a
   checkpoint, a threshold or a variant.
6. **Timing of the trained engine**: 3 rounds at 8 SMs against the deployed engine (`trt_time_sms.py`), then `ml_gsc_bench` /
   `mode_probe --gsc-green-sms 8` for the chain.

Pass = no loss against the control on 1-4, no loss against the deployed net on 5 beyond the build noise, and the timing of 6.

## Commands (WSL Ubuntu-22.04, from the repository root; no environment variable)

```bash
PX=~/miniconda3/envs/rtmo_export/bin/python          # mmpose + onnx + mmdeploy
PR=~/miniconda3/envs/rtmo/bin/python                 # mmpose + training
SRC=~/gscrt/lev2/sim90src/tools/learned              # the config's train.* modules (archive/learned-sim90-real10)

# the two exact rewrites against the modules they replace
$PR tools/learned/light/light_model.py

# a variant's config + start checkpoint (--init random: timing only)
$PX tools/learned/light/light_prep.py ~/gscrt/light/l2 --variant l2 --init teacher

# ONNX with today's top-64 interface
$PX tools/amodal_corners/pyrun.py --path $SRC:~/gscrt/joint/augsrc/tools/learned tools/learned/export/export_head_size.py \
    --config ~/gscrt/light/l2/full.py --checkpoint ~/gscrt/light/l2/init.pth --register-module tools/learned/light/light_model.py \
    --size 640x384 --out ~/gscrt/light/l2/l2_head_only.onnx --sidecar models/learned/obsolete/sim90_exposure_wide_epoch_1_head_only.onnx.json \
    --video <Logs>/bilbo/0044_manual/camera.mkv --frames 300:1201:300 --topk 64 \
    --metainfo $SRC/train/runs/sim90_blur_heavy/sim90_blur_heavy_dataset_info.py

# FP16 engine, then the 8-SM time against the deployed engine (GPU idle, 3 rounds, median)
python3 -s tools/amodal_corners/pyrun.py --path ~/ort_site onboard/net_engine.py --trt-root /opt/trt103 build \
    ~/gscrt/light/l2/l2_head_only.top64.onnx --out ~/gscrt/light/l2/l2.top64.fp16.engine --builder python --precision fp16 --decode rtmo_head
$PR tools/amodal_corners/pyrun.py --path /opt/trt103:~/ort_site tools/learned/light/trt_time_sms.py 8 \
    models/learned/obsolete/sim90_exposure_wide_epoch_1_head_only.top64.engine ~/gscrt/light/l2/l2.top64.fp16.engine
```

`models/` is not in git; run `bash tools/fetch_models.sh` to populate `models/learned/`.

## Results (2026-11-23): what was trained, and what is recommended

**Recommendation: L0 + stage D** (the deployed weights rewritten exactly, no training, with the DCC on the CPU). No variant with
kernels removed reached the control's accuracy, so none is recommended; no width cut was tried (the design forbids it).

- **Recipe as run.** The design's 1e-4 / 3e-4 moved the control off the deployed net (l0: AP 0.917 -> 0.904 and kp 0.92 -> 1.42 px by
  step 1000; the deployed fine-tune peaked at 2e-5). So the control ran at 2e-5 trunk / head and 6e-5 neck ("recipe B"). It stays on
  the deployed net: best val AP 0.9175, kp 0.93 px. l1 / l2 ran a 1500-step hint stage first (teacher head frozen, backbone + neck at
  3e-4 through it), then recipe B. Recipe B alone recovered too slowly (l2: AP 0.825 at 1500).
- **Go / no-go at 3000 steps** (val bilbo 0044; pass = AP >= 0.8982, kp <= 1.07 px; sim: accurate >= 1038, wrong <= 319, median
  ratio <= 1.10):

  | run | best val AP (step) | kp px | sim 5-15 ms accurate / wrong / median ratio | verdict |
  |---|---|---|---|---|
  | deployed | 0.917 | 0.92 | 1057 / 315 / - | - |
  | control l0 | 0.9175 (2000) | 0.93 | 1048 / 319 / 1.00 | the bar |
  | l2 | 0.8823 (2000) | 1.33 | 1005 / 330 / 1.44 | fails 1, 2, 3 |
  | l1 | 0.8729 (3000) | 1.26 | - | fails 1, 2 |
  | l2a (l2 + AIFI kept) | 0.8891 (1500) | 1.37 | - | fails 1, 2 |
  | l2s8 (stride-8 branch, zero start) | 0.797 at 500, stopped | 2.16 | - | worse than l2 at 500 |

- **Where it loses: large gates.** Per-gate median corner error by gate size (val 0044), control / l2 at 3000: 48-96 px 0.96 / 1.28,
  96-192 px 0.89 / 1.27, > 192 px 0.88 / 1.69 (p90 2.50 / 5.37). l1 (full backbone) is no better than l2, l2a (AIFI kept) is no better,
  and the stride-8 branch is worse. So no single removed part explains the loss. The neck as a whole carries what the large gates need.
- **Full run of l2** (from the 3000-step l2, constant LR to plateau, then a 2000-step cosine cooldown; 11 000 steps in all): val AP
  0.888 / 0.878 / 0.898 / 0.887 / 0.876 / 0.876 at +1000..+6000, plateau at +6000. After the cooldown (+8000): 0.883 / 1.107 px. Size
  bins after the cooldown, control / l2: 48-96 px 0.96 / 1.13, 96-192 px 0.89 / 1.00, > 192 px 0.88 / 1.22 (p90 2.50 / 3.67).
  Sim blur 5-15 ms after the cooldown: 996 accurate / 354 wrong, median ratio 1.24 (best-AP checkpoint: 1022 / 331 / 1.30). The
  control scores 1048 / 319. It fails 1, 2 and 3, so it is not adopted.
- **L0 + stage D, accuracy** (same weights as the deployed net, so any difference is FP16 build noise):
  - Bar (C++, branch build): mlgsc invalid 13 / wrong 15 / valid 304 against the deployed engine's 12 / 14 / 301 (rebuilds spread
    297-304). L0 with the in-graph DCC gives 13 / 15 / 304 too.
  - Range-trusted rows against the deployed engine, by range band (matched / only deployed / only new / matched but apart by more
    than max(5 %, 0.3 m)):

    | range | matched / only deployed / only new / apart |
    |---|---|
    | 0-3 m | 55 / 1 / 0 / 0 |
    | 3-6 m | 757 / 0 / 0 / 0 |
    | 6-12 m | 2968 / 1 / 3 / 0 |
    | 12+ m | 937 / 1 / 4 / 1 |

    The median gap is 1-11 mm. For scale, the trained control l0 moves 0-3 m 48 / 8 / 2 and 6-12 m 2958 / 11 / 34.
  - 0185, run once, read-only (`loc185.py`, camera frame): deployed accurate 1368 / wrong 207, L0 + D 1370 / 209, NEW 2, LOSS 0.
    On frames both get right the median is 0.0470 against 0.0473 m.
    - The 4 frames that differ in wrong rows (3 for L0 + D, 1 for deployed) are the same 9.4-13.7 m rows that both engines publish on
      the neighbouring frames, with the range_trusted flag flipping at its margin.
    - The scorer applies and inverts the same file tilt, so tilt cancels in this score. The flown +1.31° matters only for
      fusion-level scoring, which was not run.
- **L0 + stage D, timing** (laptop, 8-SM green context, training paused, 3 rounds):
  - Main net: 4.18 ms deployed, 2.80 ms L0 + D (-33 %).
  - `ml_gsc_bench` at 8 SMs, main frame / serial / combined p50: deployed 7.88 / 18.22 / 12.72 ms, L0 + D 6.88 / 17.18 / 11.28 ms.
  - Stage-D CPU on 0185 (`ml_detector_run`, 3 threads): 0.47 ms a frame on the laptop. On the Orin at x2.3-4 that is 1.1-1.9 ms.
- **Chain at Orin 25 W, serial, no overlap credit** (main x3.6 / x4.9 + DCC CPU + GSC net 7.8 / 10.2 + GSC solver 9.5 / 13.2):

  | main net | chain central / pessimistic | against 33.3 ms |
  |---|---|---|
  | deployed (4.18 ms) | 32.3 / 43.9 | 1.0 ms margin central |
  | **L0 + D (2.80 ms)** | **28.5 / 39.0** | 4.8 ms margin central, misses pessimistic by 5.7 |
  | l2 + D (1.89 ms; not adopted) | 25.2 / 34.6 | misses pessimistic by 1.3, and loses accuracy |

  With the one-process overlap measured on the laptop (combined / serial 0.66), L0 + D would be about 19 / 26 ms. That overlap is not
  measured on the Orin. The pessimistic case is mostly the GSC side (23.4 of 39.0), and no main net timed here closes it alone.
- **INT8 QAT**: not done. INT8 Q/DQ timing of L2 at 8 SMs (GSC's placement, convq / resq) was 2.77 / 2.78 ms against FP16's 2.60, which
  is x1.07 and fails the x0.9 bar.

## To deploy (after it passes, on Neel's word)

**Deployed 2026-11-23** (Neel: "If it's the same but faster, then do that"): L0 + stage D is the ML main net,
`models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx` (+ `.onnx.json`, `.onnx.dcc`; manifest `models-2026-11-23`,
Drive `CURRENT_USE_THESE/ml_main_net/`), named by `runs/detector/ml_main_net.yaml`; its engine is `X.engine` beside it
(`ml_setup.hpp engine_path`: a top-K ONNX). The previous files are obsolete (`models/learned/obsolete/`, Drive
`OBSOLETE_DO_NOT_USE/2026-11-23_main_net/`). The steps as planned:

1. The ONNX and its `.onnx.json` under `models/learned/` with a new name (never over the deployed files), added to the Drive
   folder and to a new manifest in `tools/models_manifests/`.
2. `onboard/net_engine.py build X.top64.onnx` on each machine (the Orin builds its own).
3. `net_engine:=` / the run profile's main-net entry pointed at it. No C++ change for L0-L2. Stage D is a separate C++ change
   (written: "Stage D as built"): export with `--topk 64 --dcc-cpu`, ship `X.top64.dcccpu.onnx` with its `.onnx.json` and `.onnx.dcc`,
   `net_engine.py build X.top64.dcccpu.onnx --decode rtmo_dcc_cpu` on each machine (copies the `.dcc` beside the engine), rebuild the ROS
   nodes from this branch, point `net_engine:=` at the engine; the engine's sidecar selects the decode, no bundle change.
4. L0 alone needs none of the training: it is the deployed weights rewritten, 4 % faster at 8 SMs (4.05 against 4.21 ms, measured
   with the deployed weights; a small gain), and needs only the bar's
   rebuild-noise check (step 1 of the final evaluation) before it could replace the deployed engine.

## Not done here

- L1 / L2 were trained and failed (see Results). The ideas left for a lighter neck are not tried: distilling at more steps with the
  neck widened back, a different neck, or removing backbone blocks only. Each needs its own go / no-go.
- INT8 QAT: the Q/DQ timing failed the x0.9 bar (x1.07), so no QAT was done.
- Stage D's CPU cost is the C++'s on the laptop, scaled to the Orin. Its GPU time at 8 SMs is measured (see Results).
- All Orin figures are predictions from the laptop at 8 SMs. No board.
