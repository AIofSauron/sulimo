# Perception at 60 fps on the Orin NX at 25 W: what it would take (design note, 2026-11-09)

!!! note "The target is 30 fps, not 60 (2026-12-06)"
    Design note (2026): the floor is 30 fps (33.3 ms) for the whole ml_gsc chain on the Orin at 25 W; 60 fps is only a stretch goal.
    The 60 fps budgets below are the study's, not a requirement.

Neel's target: the pipeline supports 60 fps, every frame processed, at the 25 W mode. That is **16.7 ms of GPU and of CPU a
frame** (CPU: 8 A78AE cores at 1498 MHz, so 133 CPU-ms a frame across the cores). There is no board until the final, so every
Orin figure here is a prediction, made with the method of `gsc-realtime.md` (fourth and fifth passes):
- the nets are anchored on YOLOv8s: central x4.1 the laptop, pessimistic x4.1 x 1.3;
- the solver is built up from per-kernel laptop times and launch shapes;
- the GPU clock is scaled x2.25 from MAXN's 918 MHz to 25 W's 408 MHz;
- the pessimistic case takes no credit for overlap between the nets.

Nothing here is trained or built yet. The rules stand: no 0185, no fitting on the bar logs (0200 / 0135 / 0127), design before
training.

## Where it stands at 25 W (HEAD 3e0e7a9: preemptive MSAC, the one-pass and preemptive print, the fused LM refine)

GPU ms a frame:

| part | central | pessimistic |
|---|---|---|
| main net, top-K 128, FP16 (i8a INT8) | 21.2 (16.9) | 27.5 (21.9) |
| GSC net E2 L, FP16 | 10.1 | 13.2 |
| GSC solver (IPPE + supports, refines, print, round trips) | 12.4 | 16.4 |

| mode, every frame | GPU central / pessimistic | at 30 fps (33.3 ms) | at 60 fps (16.7 ms) | CPU cores, central / pessimistic |
|---|---|---|---|---|
| ml_gsc FP16 | 35-44 / 57 | misses: x1.1-1.3 / x1.7 | **misses by 18-27 / 40 ms: x2.1-2.6 / x3.4** | 3.5 / 5.4 of 8 (fits) |
| ml_gsc i8a | 31-40 / 52 | misses: x0.9-1.2 / x1.6 | **misses by 14-23 / 35 ms** | the same |
| v3_gsc | 22.5 / 29.6 | fits | **misses by 6 / 13 ms: x1.35 / x1.8** | 6.7 / 10.9 of 8 (**pessimistic misses**) |
| main net alone | 21.2 / 27.5 | fits | misses on its own | - |

How the CPU column is built (per frame at 60 fps):
- V3 runs 61-100 ms a frame single-threaded. That comes from the board's V1pV2 49 ms at 25 W x 1.24-1.36, or from the x2.3
  laptop rule. At 60 fps it needs 3.7-6.0 cores in frame-parallel.
- GSC's chain host CPU is 33-58 CPU-ms a picture, so 2.0-3.5 cores at 60 Hz.
- The main-net node host is about 0.5 core; fusion, the estimator and ROS about 1.

## The levers, ranked by what they buy at 25 W

Figures are GPU ms a frame, pessimistic (central about 0.77x).

| # | lever | buys (pessimistic) | cheap offline go/no-go | training |
|---|---|---|---|---|
| 1 | **GSC every 2nd frame at 60 fps (30 Hz), main net every frame** | GSC 29.6 -> 14.8 a frame | real logs: done, see below. The sim study (60 vs 30 fps capture, 15-60 Hz) decides | none |
| 2 | **lighter main net**: width x0.5, K 128 -> 64, INT8 convs (and possibly 512 x 320) | main 27.5 -> 8.3-11.6 | K 64 and 512 x 320: export the current net and score the bar (no training). Width: a short distillation run on non-test data | 1-3 GPU-days, distilled from the current net |
| 3 | **solver cuts**: refine iterations on a cell subset with the last ones on all cells; fewer refine candidates (13 -> 7); the round trips as one CUDA graph | solver 16.4 -> about 8-10 | the laptop kernel times plus the bar (byte-identity is not expected; lines 1-4) | none |
| 4 | **smaller GSC net**: a partial shared trunk (main backbone + a private stride-8 tower, -2.7 of 4.9 GMAC), or GSC trunk INT8 with QAT | GSC net 13.2 -> about 8.4 (partial share) or about 9 (QAT INT8) | partial share: the frozen-trunk probe as in 3(a), 1-1.5 GPU-h. QAT: a 1-2 GPU-h fine-tune, bar lines 1-4 | hours |
| 5 | V3 frame-parallel (v3_gsc) | CPU only: V3's 3.7-6 cores fit at 60 fps only with GSC's CPU halved (lever 1) | a laptop bench of V3 threads x frames | none |
| 6 | GSC only after a main miss (triggered) | average power, not the worst case: in miss stretches (up to 7 s) it runs as always-on | the 14-37 % miss fraction is known | none |
| - | full shared trunk, heads only (3a) | would have been GSC net 13.2 -> 4.5 | **done: NO-GO** (below) | - |
| - | DLA offload | GPU -14 to -24 | needs a board; it can't be the plan | - |
| - | frame dropping (newest-wins) at today's cost | - | **fails** the bar (fifth pass) | - |

### Lever 1: GSC at a lower rate, main net every frame (real-log test, `rt/throttle_rows.py`)

Run on 30 fps logs, policy frame, against the full-rate rows:

| GSC rate (main net every frame) | gaps over 0.25 s | worst gap 0127 | line 4 (GSC valid) |
|---|---|---|---|
| 30 Hz (every frame, reference) | 5 / 4 / 0 | 0.084 s | 304 |
| 25 Hz | **5 / 4 / 0, unchanged** | 0.138 s | 236 (fewer GSC rows by construction) |
| 20 Hz | 6 / 4 / 0: one new gap on 0200 | 0.136 s | 201 |
| 15 Hz | 6 / 4 / 3 | 1.600 s | 142 |
| 5.6 Hz | fails | 0.536 s | 61 |

- At 25 Hz or more no gap over 0.25 s is added. The 0127 worst gap stays well under 0.25 s, but line 1 still fails, because
  the bar compares with the base (0.118 s limit).
- 20 Hz adds one gap. 15 Hz breaks 0127.
- So at 60 fps, GSC on every 2nd frame (30 Hz) is likely to hold the gaps. The sim study decides.
- Line 4 has to be re-based for a lower GSC rate: it counts GSC rows.
- This is not "every frame processed" for GSC. Neel should confirm that GSC at 30 Hz beside a 60 Hz main net meets the
  intent.

### Lever 2: a lighter main net

- Where the top-K net's time goes (laptop per-layer profile): the conv share is about 64 % (backbone, neck, conv_pose); the
  rest, 36 %, is the DCC pose head on the K anchors plus the attention encoder, which is memory-bound.
- Width x0.5 cuts conv MACs x0.25. At small sizes the time falls less: YOLO11 n against s is 3.3x the FLOPs for 1.67x the T4
  time. Taken as x0.35-0.5 on the conv time, then INT8 x0.7.
- K 64: the most anchors above tau 0.5 on any frame of the three logs is 47, and 67 above 0.4. That makes the DCC part about
  x0.55.
- Predicted: 27.5 x (0.64 x 0.35-0.5 x 0.7 + 0.36 x 0.55) = **9.8-11.6 ms** pessimistic. With 512 x 320 as well: 8.3-9.6.
- Literature:
  - RTMO-s against -l: 9.9 M against 44.8 M parameters, COCO AP 0.677 against 0.724 (mmpose; arXiv 2312.07526).
  - Dropping the P3 head saved little time on a GPU and a lot on a CPU, so the head's cost is not FLOPs alone.
  - DWPose-style two-stage distillation recovers about 1.7 AP for a student at 20 % extra training time.
  - MonoRace (A2RL 2025 winner, arXiv 2601.15222) runs a small U-Net GateNet on a 384 x 384 crop at about 90 Hz on an Orin NX.
- Cheap go/no-go first, no training:
  - (a) export the current net with K 64 and score the bar: exact if no frame has more than 64 anchors above tau;
  - (b) export it at 512 x 320 and score (GSC at 512 x 320 failed line 2, so expect a retrain);
  - (c) for width, a 2-4 GPU-hour distillation run on non-test logs plus sim at 5-15 ms exposures, judged on validation keypoint
    error, before any full run.

### Lever 3: solver cuts (no training)

- What is left of the 16.4 ms (25 W pessimistic):
  - refines 10.8 (about 100 LM refines a picture, 9.3 iterations each, latency-bound on 1.5 blocks an SM);
  - print 2.5;
  - IPPE + supports 1.8;
  - 14.5 round trips.
- The fused LM saved only 13 %: the per-iteration serial work (the 6 x 6 solve on thread 0, the syncs) is a large share.
- Options:
  - iterations on a quarter of the cells, the last two on all (the same preemptive idea that left the supports byte-identical
    here);
  - 7 refine candidates in place of 13, where the candidate check shows the first candidate never moved;
  - the 6 x 6 solve spread over a warp in place of thread 0;
  - the round trips in one CUDA graph.
- Predicted about 8-10 ms pessimistic, judged on the bar.

### Lever 4: the shared trunk

- **3(a), heads only on the frozen main trunk: NO-GO.**
  - Commit cc3caf8, `tools/amodal_corners/gsc/shtrunk/`.
  - The main trunk's arm misses lines 3-4 by 1-5 rows. So does a same-budget control on GSC's own trunk.
  - But its validation losses stay well above the control's (sim loss -3.56 against -4.68, sim member accuracy 0.90 against
    0.96), and they had plateaued.
  - On close-range single gates it calls 9t / 9b members. The main neck does not carry the member and opening-centre signal
    that E2 L's stride-8 tower does.
- Literature: one-trunk multi-task nets (YOLOP: three single-task nets of about 15 ms each against 24 ms together, within about
  1 point except lanes) suggest a joint fit can share. That changes the main net: a retrain of about 6-10 GPU-hours, plus
  re-qualifying both nets.
- The cheaper probe: share the backbone and neck, keep a private stride-8 tower for GSC. It saves 2.7 GMAC, needs no change to
  the main net, and costs 1-1.5 GPU-hours.

## Combinations (25 W, GPU ms a frame, pessimistic / central)

| combination | ml_gsc | v3_gsc |
|---|---|---|
| today | 57 / 44 | 29.6 / 22.5 |
| 1 (GSC 30 Hz) | 42 / 32 | 14.8 / 11.3 (GPU fits; CPU 5.7-8.9 cores, the pessimistic case over 8) |
| 1 + 3 | 38-39 / 29-30 | 10.6-11.6 / 8-9 |
| 1 + 2 + 3 | **19-23 / 15-18** | - |
| 1 + 2 + 3 + 4 | **16.5-21 / 13-16** | 8.2-9.2 / 6.4-7.1 |
| 2 + 3 + 4, GSC every frame | 25-30 / 19-23 | 16.4-18.4 / 12.7-14.2 |

- **ml_gsc at 60 fps fits the central case only with levers 1 + 2 + 3 + 4** (13-16 ms; 1 + 2 + 3 gives 15-18). The
  pessimistic case (16.5-21) still sits at the line or up to 4 ms over.
  - The rest has to come from the main net going below x0.5 width, or from the DLA once a board can validate it.
  - If GSC must also run every frame, nothing on this list reaches 16.7 at 25 W.
- **v3_gsc reaches the GPU budget with lever 1 alone** (14.8 pessimistic) and with margin with 1 + 3 (11 ms).
  - Its limit at 60 fps is the CPU: V3 is 3.7-6 cores at 60 fps.
  - A cheaper V3, or V3 on every 2nd frame (which the gap study would have to allow), is the lever there.
- **Order of work (no board needed):**
  1. lever 1's sim study;
  2. lever 3 (no training, judged on the bar);
  3. lever 2's no-training exports (K 64, 512 x 320), then a short distillation probe;
  4. lever 4's partial-share probe.
- The startup self-timing check picks the mode at the venue, against the configured camera rate, from what the board
  actually measures.

### Lever 3, first cut measured (2026-11-10): lazy refine batches, NO-GO

- The idea: the serial candidate loop stops at n_refine solutions or 2 n_refine tries, so refine a first batch of 1 + n_refine (7)
  candidates and the rest only when the loop reaches them. Exact by construction: rows on the three bar logs identical to HEAD's
  (0 differing of 1762 / 2170 / 720).
- It does not pay. The loop consumes most of the 13 speculative refines: refines a picture 100.5 -> 94.0 (-6 %), but a second launch
  on 2.1 of 8.3 solves a picture, so round trips 14.5 -> 16.6 and refine kernel time 1.77 -> 2.01 ms (laptop, frodo stride 4, 4 group
  threads, GPU idle). Not landed.
- So "7 refine candidates in place of 13" would change the output (the loop reads past 7). The remaining lever-3 items cut the cost of
  each refine (iterations on a cell subset, the 6 x 6 solve over a warp) rather than their number.

### Lever 3, second cut measured (2026-11-10): refine iterations on a cell subset (`gsc_fast_ref_sub`, was GSC_FAST_REF_SUB; opt-in, default off)

- k_refine runs its LM iterations on every k-th cell until they converge (or iters - last are spent), then one full pass at the current
  pose and at most `last` iterations on every cell; every output (sums, support, inliers, d2, the covariance's H) comes from full passes.
  Unset: byte-identical to HEAD (0 differing rows on the three logs).
- Laptop (frodo stride 4, 4 group threads, GPU idle, two rounds): refine kernels 1.79-1.83 -> 1.58-1.61 ms with 4,2 (-12 %), 1.68-1.72
  with 2,2; LM iterations +7.5 % / +10 %. Round trips unchanged.
- Bar (policy frame, against sc_q4_16): 4,2 invalid 13 -> 14 (mlgsc) / 33 -> 34 (v3gsc), valid GSC 304 -> 302 / 93 -> 90; 2,2 the
  same within one row. Strict lines 3-4 fail by 1-3 rows, inside the solver's own perturbation noise (a K=128 engine rebuild alone moves
  +-3 invalid / 7 valid, cheap_variants/RESULTS.md), but the gain is small.
- Why small on the laptop: cutting 3/4 of the cell work in most passes saved only 12 %, so the per-iteration serial part (thread 0's
  6 x 6 solve and so3, the block reductions' syncs) is most of a refine there, with ~1.3 refine blocks per SM. On the Orin (8 SMs, up to
  12 blocks of 128 threads resident each) the ~100 refines of a picture fit in about one wave, so the serial parts overlap across blocks
  and the cell work is a larger share: the subset should save more there. Not predictable without a board; left opt-in.

### The solver at an Orin-like SM count (2026-11-10): CUDA green contexts on the laptop

- `gsc_green_sms:=N` (`set_options(green_sms=N)`; the environment variable GSC_GREEN_SMS until 2026-11-11; diagnostics, default 0 = off) runs the GSC solver's kernels in a CUDA 13 green context limited to N SMs (driver API
  through dlopen; works under WSL). With N = 8 the laptop has the Orin NX's SM count and wave structure; only the clock (and the
  architecture, sm_89 vs sm_87) still differ.
- frodo stride 4, two rounds, 4 group threads (GPU idle): solver kernels 2.68-2.74 ms on 76 SMs -> 2.94-2.98 ms on 8 SMs (+10 %);
  refines 1.78-1.81 -> 1.98; one group thread: 2.73 -> 2.85 ms.
- So the solver's kernels are not SM-bound: a refine launch has 12 blocks on average (30 at most), under 2 per SM even on 8 SMs. Each
  block's time is its own serial chain (per LM trial: a pass over the cells, a 30-value block reduction, thread 0's 6 x 6 solve and
  so3 step, the syncs). The Orin's time is that chain at 408 MHz: about the laptop's 8-SM kernel time x the clock ratio (x 3.6-4.9 for a
  1.5-2.0 GHz laptop SM clock), 10.6-14.6 ms for the kernels, in line with the 12.4 / 16.4 ms prediction.
- The subset refine at 8 SMs: 1.98 -> 1.74 ms (-12 %, the same as on 76 SMs). The lever left in the refine is the per-trial serial
  chain, not the cell work and not the SM count: next, time its parts inside the kernel (clock64 stamps) before changing it.

### Lever 3, third cut measured (2026-11-10): the refine's per-trial chain (landed, default, bit-identical)

- **Where a refine block's time went** (clock64 stamps on thread 0, staging build only; 8 SMs, frodo stride 4, one group thread):
  190.7 k cycles a block, 16.3 LM trials a block. A trial was about 51 % the pass over the cells, 23 % `block_sum<30>`, 22 % thread 0's
  6 x 6 solve + so3 step, 3 % the accept and its sync. The rest (21 %) is the first pass and the per-iteration bookkeeping.
- **Why the reduction cost that much.** 150 dependent shuffles a warp, lane 0 storing 30 values one by one, a broadcast of the 30 sums
  back to every thread, and 3 syncs. Plus `acc[threadIdx.x]` (a runtime index), which put the 30 sums in local memory.
- **The change** (k_refine; `block_sum30_to`):
  - **The warp step is a transposed butterfly.** Each xor step halves the values a lane carries: 31 shuffles a warp, and every lane
    stores one sum. Two syncs. The sums stay in shared memory; nothing is broadcast back.
  - **The sums are double-buffered and the poses live in 5 slots.** An accepted trial is an index change that every thread decides
    alike from the same shared sums. That removes the accept sync, the 30-value copy and its sync.
  - **The damped solves come in batches.** Lane 0 of warps 0-3 solves at lambda x 1, 10, 100, 1000 at once (by repeated x 10, so bit
    for bit the lambdas the loop reaches after 0-3 rejections). Only the first trial of an iteration (and a 5th) waits for a solve.
  - **Lambda, the d2 slab index and the accept flag live in registers.**
  - **solve6 reads the packed sums in place.** No 6 x 6 copy, and one less sync an iteration.
  - **Both kinds of select are bitwise and templated.** Without that, a ternary on the lane bit or a rolled loop indexes the array at
    run time, and the array lives in local memory (checked in SASS: k_refine's local loads and stores 209 -> 13; the 13 left are sinf's
    never-taken huge-argument path).
- **The outputs are bit-identical.** The butterfly pairs the same lanes in the same order as the shuffle-down tree, the warps are added
  in the same order, and every trial sees the same lambda and pose. On the three bar logs, default and `gsc_fast_ref_sub` 4,2, 0 rows
  differ of 1762 / 2170 / 720.
- **Measured:**
  - Cycles a block (clock-independent; the old figure carries the stamps' few-% overhead):
    - before: 190.7 k;
    - with the reduction and the buffers: 144.4 k;
    - plus the batched solves: 136.4-137.7 k (-28 % in all).
  - Laptop kernel time, GPU idle, two rounds:

    | Configuration | Refine kernels (ms) | Solver kernels (ms) |
    |---|---|---|
    | 8 SMs, 4 group threads, before | 1.99-2.03 | 2.93-3.00 |
    | 8 SMs, 4 group threads, after | 1.55-1.59 (-22 %) | 2.48-2.53 (-16 %) |
    | 8 SMs, 1 group thread, before | 2.11-2.19 | 2.79-2.95 |
    | 8 SMs, 1 group thread, after | 1.56 | |
    | 76 SMs, before | 1.78-1.83 | 2.63-2.83 |
    | 76 SMs, after | 1.40-1.45 | 2.29-2.50 |

  - **Orin 25 W, scaled from the 8-SM kernel time by the clock ratio:** the solver kernels about 8.9-12.4 ms, down from 10.6-14.6 ms.
- **Unrolling the cell loop by 2 does not pay.** It is meant to overlap two cells' latency chains, but cycles a block went 144.4 k ->
  142.9 k (-1 %). Not landed.
- **What is left a trial is mostly the cell pass.** Next options there:
  - more threads a refine block. This changes the summation order, so it needs a bar check;
  - the problem's arrays staged in shared memory.

### Lever 3, fourth cut measured (2026-11-10): the solve in one round trip, and 7 refine candidates (both opt-in, default unchanged)

Neel's ruling today: GSC runs on every frame at 60 fps, so the whole ml_gsc chain has to fit 16.7 ms at 25 W. This cut went after the
waits between the solver's steps: the host round trips, and the speculative refines.

- **`gsc_fast_solve1:=true`: a solve in one GPU call** (`fast::solve_round`, opt-in, bit-identical; a node parameter of gsc_node / ml_gsc_node and `--gsc-fast-solve1 1` on mode_probe / ml_gsc_bench since 2026-11-11, was the env var GSC_FAST_SOLVE1).
  - Before: a solve was two calls. The first ran the draws' IPPE poses and supports; the host then sorted them, picked the refine
    candidates and sent them back down in a second call.
  - Now the candidates are picked on the device (`k_cands`, one warp), and the refines follow in the same call, with no host sync
    in between.
  - The host still computes its own candidates (the exact numpy order, FP64 distances). Wherever a start differs, it refines its
    own in a second call (10 % of the one-call solves, mostly where the 64 fully supported poses run out before 13 candidates). So
    the output is the two-call path's by construction.
  - **Rows: 0 differ of 1762 / 2170 / 720**, with and without `gsc_fast_ref_sub:=4,2`, and with `gsc_fast_ncand:=7` against its
    own rows.
  - Only preemptive solves use it, where the pool is the top 64. The others (small groups, 512 fully supported poses) keep two
    calls. Round trips a picture 14.5 -> 12.9.
- **The candidates kernel costs about what the round trip saves.** Measured with clock64 on the laptop:

  | k_cands version | cycles a call |
  |---|---|
  | block-wide bitonic sort of all 512 poses, then greedy (it covered every solve: 14.5 -> 11.3 round trips) | 29 k (the sort 23 k) |
  | argmax-and-rule-out, one candidate a round | 41 k |
  | one warp over the top 64 (kept) | 13 k |

  - At 408 MHz, 13 k cycles is 32 us a call. The Orin model gives a round trip 30-60 us.
  - On the laptop, host time a picture went down 0.3-0.5 ms (WSL's wake-ups are expensive). The kernel time did not change beyond
    noise.
  - So it stays opt-in. Whether it pays depends on the board's real round-trip cost, which is unmeasured: a mode-probe A/B there.
- **`gsc_fast_ncand:=k`: at most k refine candidates a solve** (opt-in; a node parameter and `--gsc-fast-ncand k` since 2026-11-11, was GSC_FAST_NCAND; changes the rows: 148 / 136 / 20 differ).
  - Default 1 + 2 n_refine = 13.
  - **The bar passes with 7, strictly** (policy frame, against sc_q4_16). The sums are unchanged or better:

    | mode | invalid | wrong sb / interp | valid GSC |
    |---|---|---|---|
    | v3gsc | 33 -> 33 | 35 -> 35 | 93 -> 94 |
    | mlgsc | 13 -> 13 | 15 -> 15 | 304 -> 304 |

    Worst gaps and gap counts are unchanged; medians and p90s move by 0.1 mm or less.
  - Refines a picture 100.5 -> 81.8 (-19 %), LM iterations 932 -> 784.
- **Timed** (GPU idle, frodo 0200 stride 4, 441 pictures). Rounds 1-2 complete; round 3 was cut short when a training job took the
  GPU, so its rows are left out where it overlapped. Solver kernel ms a picture, min-max (mean):

  | configuration | round trips | 76 SMs, 4 threads | 8 SMs, 4 threads | 8 SMs, 1 thread | Orin 25 W (8 SMs, 4 threads, x3.6-4.9 + round trips x30-60 us) |
  |---|---|---|---|---|---|
  | HEAD (before) | 14.5 | 2.45-2.60 (2.52) | 2.33-2.55 (2.46) | 2.19-2.72 (2.45) | 9.3-12.9 ms |
  | this build, default | 14.5 | 2.38-2.42 (2.40) | 2.43-2.61 (2.51) | 2.25-2.77 (2.43) | 9.5-13.2 ms |
  | `gsc_fast_solve1:=true` | 12.9 | 2.37-2.50 (2.44) | 2.44-2.56 (2.52) | 2.33-2.42 (2.38) | 9.5-13.1 ms |
  | `gsc_fast_ncand:=7` | 14.5 | 2.38-2.43 (2.41) | 2.46-2.54 (2.50) | 2.14-2.26 (2.20) | 9.4-13.1 ms (8.4-11.7 on the 1-thread basis) |
  | both | 12.8 | 2.49-2.53 (2.51) | 2.40-2.43 (2.41) | 2.26-2.36 (2.31) | 9.1-12.6 ms |

- **Verdict: NO-GO on the default.** Neither change moves the Orin prediction beyond the run-to-run noise (+-0.2 ms on the laptop).
  - The round trips are 0.4-0.9 ms of the 9-13 ms. Picking candidates on the device costs, at 408 MHz, most of what a saved
    round trip would buy.
  - With 4 group threads, the refine launches' time is set by each launch's slowest refine, not by how many refines it holds. So
    13 -> 7 candidates cuts 19 % of the refines but only about 10 % of the kernel time on one thread, and nothing visible on four.
  - NCAND=7 is a free bar-neutral option, worth turning on if the board shows the refine count matters there.
- **What is left is the critical path of one refine**: up to 25 iterations, about 8.4 k cycles a trial. The levers there change the
  summation order or the stopping rule, so they need the bar:
  - more threads a refine block;
  - a looser convergence test. Today it is a step norm under 1e-6, which is near FP32 resolution. How many refines run to the cap
    is not yet counted.
- Scripts (scratchpad): the timing `t5.sh` (3 rounds, GPU-idle check before every run), the rows `r4.sh`, the cycle stamps
  `ed_kc.py` (staging only).
