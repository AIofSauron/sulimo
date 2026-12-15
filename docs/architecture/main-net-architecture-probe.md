# A faster main net: the architecture probe (design note, 2026-11-10; nothing trained)

!!! note "The target is 30 fps, not 60 (2026-12-06)"
    Design note (2026): the floor is 30 fps (33.3 ms) for the whole ml_gsc chain on the Orin at 25 W; 60 fps is only a stretch goal.
    The 60 fps budgets below are the study's, not a requirement.

**Why.** At 60 fps on the Orin NX at 25 W the frame budget is 16.7 ms of GPU (`perception-60fps-25w.md`).
- Today's main net (RTMO-t, top-K 64, FP16) is predicted at about 23.8 ms pessimistic on its own.
- With GSC at 30 Hz and the solver after lever 3, the main net would have to come down to about 8 ms pessimistic for ml_gsc to fit.
  That is roughly a 3x cut.

**What we already knew:**
- The first half-width test (2026-11-10) measured 369 TensorRT layers and 2.45-2.72 ms against today's 196 and 2.0-2.44 ms. It
  concluded that width is not the lever and that small channels lose conv + activation fusion.
- **That test was flawed** (found in the probe below). A default random init leaves every bias and BN statistic at exactly 0 or 1.
  torch.onnx then de-duplicates the equal tensors behind Identity nodes, and TensorRT stops folding them. Today's net built that
  way also has 367 layers.
- With distinct random values, half width is 203 layers and 2.01 ms on the laptop, and 2.92 against 4.43 ms at 8 SMs (table
  below). Width does buy time, mostly at an Orin-like SM count.
- Where the 196 layers' time goes (TensorRT per-layer profile, deployed top-64 engine):
  - convs 69 %, of which the two pose towers (`conv_pose.0/1`, 3 convs each at stride 16 and 32) are 18 % on their own;
  - element-wise / reshape / gather ("other") 24 %;
  - attention + matmul (the AIFI encoder layer and the DCC head's GAU) 7 %.
- So the net is bound by per-layer latency and by small non-conv kernels, not by arithmetic.
  - On the Orin at 408 MHz each layer's fixed cost is larger still.
  - The lever is fewer, fatter kernels, and less work after the convs.

## Literature

- **Latency is not FLOPs.**
  - MobileOne (Vasu et al., CVPR 2023): on mobile accelerators, latency tracks memory access and the number and branching of ops
    far better than FLOPs or parameters.
  - RepVGG (Ding et al., CVPR 2021) trains multi-branch blocks and folds them at inference into one 3 x 3 conv + activation each:
    one fused kernel per layer.
- **Keypoint heads.**
  - YOLO-Pose (Maji et al., CVPRW 2022) and mmpose's YOLOX-Pose regress the keypoints directly in the dense head, trained with an
    OKS loss. No per-instance stage after the convs.
  - RTMO (Lu et al., CVPR 2024, arXiv 2312.07526) adds the Dynamic Coordinate Classifier (1-D bins per coordinate on the top
    anchors) because plain regression was less accurate. That accuracy is what our PnP needs, so a regression head has to prove
    its corner error on our data, not on COCO.
  - SimCC (Li et al., ECCV 2022) / RTMPose (Jiang et al., 2023) show the 1-D classification can live inside a small dense head.
- **The encoder.** RT-DETR (Zhao et al., CVPR 2024) put one attention layer (AIFI) on the coarsest map only, as cheap; on our small
  maps its LayerNorm / reshape kernels are part of the 24 % "other".
- **Gate racing.**
  - MonoRace (A2RL 2025 winner, arXiv 2601.15222) runs a small U-Net (GateNet) on a 384 x 384 crop at about 90 Hz on an Orin NX,
    with corner heatmaps and a grouping step.
  - This is the strongest evidence that a few-kernel net reaches our rate on our board class. It changes the output (heatmaps, not
    instances), so the downstream changes too.

## Candidates for the timing probe (random weights, no training)

Each is a config change on today's net unless marked. All are exported top-64 FP16 with today's path where the head allows it
(`export_head_size.py`, `net_engine.py build`, `trt_stats.py time`), and timed exactly as the half-width test.

| # | candidate | what it removes | accuracy risk |
|---|---|---|---|
| P0 | today's net | reference | - |
| P1 | no AIFI encoder layer (HybridEncoder with the CCFF neck only) | attention, LayerNorm, reshapes | low: one layer on the stride-32 map |
| P2 | one level, stride 16 only (drop the stride-32 branch and its pose tower) | half the head towers, the second level's gathers | far / large gates: the stride-32 anchors; check far-gate recall |
| P3 | 512 x 320 input | about 0.64x the pixels in every layer | small far gates; GSC at 512 x 320 failed line 2 |
| P4 | YOLOX-Pose head (direct regression of the 8 corners + per-corner score) in place of the RTMO / DCC head, on P1 + P2 | the top-K gather, the DCC's GAU and bins, the decode | **corner precision**: the main risk; needs the corner-error test below |
| P5 | RepVGG-style re-parameterised backbone at today's widths (plain 3 x 3 stages at inference) | the CSP split / concat / add kernels | low to medium: needs a full retrain, not a fine-tune |
| P6 | a GateNet-like U-Net, corner heatmaps at stride 4 (plain torch, timing only) | the whole instance head | a different downstream (grouping); a bound on what few kernels buy |

**Measured for each:**
- the laptop median over 3 runs, GPU idle;
- the TensorRT layer count and the per-layer split (conv / other / attention);
- the same engine at 8 SMs. TensorRT runs in a CUDA green context made current before the execution context, as `gsc_green_sms`
  does for the solver. That takes the SM count out of the laptop-to-Orin ratio, leaving the clock.
- **The Orin 25 W prediction both ways:**
  - the laptop ratio (x 4.1 central, x 4.1 x 1.3 pessimistic, x 2.25 for the 25 W clock, i.e. today's x 11.85);
  - the 8-SM time x the clock ratio.
  The two differ most for a latency-bound net, which is the point of measuring both.

**Go / no-go for any training:** a candidate goes forward only if it is predicted at **8 ms or less pessimistic** at 25 W, and only
with Neel's word after he has seen this note and the timings.

## If a candidate passes: the cheapest accuracy test (only after Neel's go)

- **Distillation, not a from-scratch run.**
  - The teacher is the deployed net (its EMA weights), on non-test data only.
  - The training mix is today's: real non-test logs, sim at 5-15 ms exposure, backward gates positive, hidden corners kept.
  - About 2-4 GPU-h per candidate.
  - For P4 the targets are the teacher's top-anchor corners and scores (output KD), plus the labels.
- **Judged on (non-test only, checkpoint chosen on non-test validation):**
  - main AP on bilbo 0044 within N = 0.0193 of the teacher;
  - corner error on the 12 non-test labelled logs' corners against the teacher's (median and p90 px, visible and occluded);
  - the PnP pose error of matched rows against the label-fit truth (the `est_i` scorer).
- **Then:**
  - the bar (location gain against today);
  - 0185 once at the end, read-only.

## Cost

- **Timing probe:** about 1 hour of laptop time, no GPU training. Engines and logs go in `~/gscrt/arch/`.
- **Accuracy test:** 2-4 GPU-h per candidate that passes the timing. P5 and P6 need a full training run instead (1-3 GPU-days), so
  they come last and only if P1-P4 cannot reach 8 ms.

## Timing probe results (2026-11-10; random weights, nothing trained)

**Setup.**
- Laptop RTX 4090, TensorRT 10.3 FP16, batch 1, 640 x 384 unless noted.
- Every parameter and BN statistic is given a distinct random value (see the flawed first test above).
- Each figure is the median of 3 rounds, GPU idle. Round-to-round noise is 0.1-0.3 ms.
- "8 SMs": the same engine in a CUDA green context of 8 of the 76 SMs.
- Scripts are in the session scratchpad (`arch/`); engines and logs are in `~/gscrt/arch/`.

**RTMO path** (today's export: top-64, DCC decode in the engine):

| | candidate | layers | laptop ms | 8 SMs ms |
|---|---|---|---|---|
| ref | the deployed engine | 196 | 2.33 | 4.17 |
| P0 | today's net | 193 | 2.56 | 4.43 |
| P1 | no AIFI | 189 | 2.34 | 4.13 |
| P2 | one level (stride 16), backbone kept | 183 | 2.00 | 3.80 |
| P2t | one level, backbone cut after stride 16 | 145 | 1.79 | 4.41 |
| P3 | 512 x 320 | 200 | 2.03 | 4.04 |
| P1P2 | no AIFI, one level | 146 | 1.84 | 3.60 |
| P1P2t | no AIFI, one level, backbone cut after stride 16 | 136 | 1.29 | 3.05 |
| P5 | RepVGG plain backbone | 149 | 1.78 | 4.31 |
| HW | half width | 203 | 2.01 | 2.92 |

**Generic path** (raw backbone + neck + head convs, no DCC / top-K / decode):

| | candidate | layers | laptop ms | 8 SMs ms |
|---|---|---|---|---|
| P0 | today's net | 171 | 2.02 | 3.55 |
| P1P2t | no AIFI, one level, backbone cut after stride 16 | 98 | 1.16 | 2.31 |
| P4 | regression head (YOLOX-Pose module) on P1P2t | 113 | 1.06 | 2.21 |
| P4s | P4 with one stacked conv | 101 | 0.98 | 2.06 |
| P6 | U-Net, 8 corner heatmaps at stride 4 | 27 | 0.28 | 1.00 |

The generic P4 / P4s / P6 timings carry no decode. The DCC / top-K / decode part of today's net costs about 0.5 ms on the laptop
(P0 RTMO path against P0 generic).

**What it says.**
- An Orin-like SM count is only 1.7x slower than the full laptop GPU for every net. So these nets are latency-bound, and kernel count
  matters far more than MACs (P5 has 1.6x P0's MACs and is faster).
- **Orin 25 W prediction from the 8-SM time** (x 3.6-4.9 for the clock):

  | net | predicted ms |
  |---|---|
  | deployed | 15.0-20.4 |
  | HW | 10.5-14.3 |
  | P1P2t | 11.0-14.9 |
  | P4s | 7.4-10.1 |
  | P6 | 3.6-4.9 |

  - The Orin's memory bandwidth (about 102 GB/s, about 5.6x below the laptop's) pushes the memory-bound "other" layers toward the
    pessimistic end.
  - The older laptop-ratio rule (x 9.2 central, x 12.0 pessimistic) gives 21.4 / 28 ms for the deployed engine, so the two methods
    disagree by about 1.4x for this net. The board decides.
- **Against the 8 ms pessimistic bar:**
  - nothing in the RTMO family passes, alone or (on these numbers) combined;
  - the direct-regression head on the cut backbone (P4s) reaches it only centrally;
  - only the U-Net (P6) passes with margin, but it changes the downstream (corner heatmaps plus a grouping step, MonoRace-style).
- **Next, timing only, before any training proposal:**
  - the combination half width + P1P2t + P4s;
  - a P6 variant with a light instance output (per-gate centre heatmap + corner offsets) and its decode timed in;
  - P6 at 512 x 320.
  The accuracy questions (P4's corner precision, P6's grouping) come only after Neel's go.

### Second round (2026-11-10): combinations, with the decode timed in

Same method; engines deleted after timing, logs in `~/gscrt/arch/`.
- **Q1:** half width + P1P2t (backbone cut after stride 16, no AIFI, one stride-16 level).
- **Q2:** Q1 with the regression head (one stacked conv, 48-channel towers).
- **U1 / U2:** the U-Net with a centre heatmap + 16 corner-offset channels at stride 4, at 640 x 384 / 512 x 320.
- "+ decode": in-graph decode. For Q2: scores, keypoints from offsets and anchors, top-64. For the U-Nets: peak NMS by 3 x 3
  max-pool, top-16, offset gather.

| | layers | laptop ms | 8 SMs ms | Orin 25 W predicted (8 SMs x 3.6-4.9) |
|---|---|---|---|---|
| Q1, RTMO head (top-64 DCC) | 143 | 1.27 | 2.25 | 8.1-11.0 |
| Q1, generic (no DCC) | 102 | 0.88 | 1.68 | 6.0-8.2 |
| Q2 + decode | 96 | 0.67 | 1.32 | **4.8-6.5** |
| U1 + decode | 35 | 0.39 | 1.32 | **4.8-6.5** |
| U2 + decode | 34 | 0.36 | 1.03 | **3.7-5.0** |

- The decode is free for Q2 (inside noise). It adds about 0.1 ms on the laptop and 0.33 ms at 8 SMs for the U-Nets (8 more
  layers).
- Keeping the DCC on Q1 costs about 0.4 ms laptop / 0.6 ms at 8 SMs, and leaves it at the 8 ms line.
- **Two shapes clear 8 ms pessimistic with margin:**
  - Q2, a half-width RTMO-style trunk with a direct-regression head. The detector stays an instance detector, so the downstream
    (NetStage, PnP) is unchanged.
  - The U-Net (U1 / U2). It changes the downstream (grouping corners into gates).
- The open question for both is accuracy:
  - Q2: corner precision without the DCC;
  - U-Net: grouping on nested and stacked gates.
  This is where the distillation test above (on Neel's go) starts. Q2 first: it changes the least.

Nothing trains until Neel has seen this.
