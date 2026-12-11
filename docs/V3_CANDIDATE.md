# The V3 detector candidate (Track C)

**What it is:** V1pV2, the flown detector, plus what passed its bars:

- `DET_V3_SEG_CHROMA`: the shaded ring, made cheap (section 2);
- `DET_V3_FILTER_COLOUR_GUARD_FIX`;
- the label sweep's two stage-2 keys, `DET_MERGE_IOU` 0.6 and `DET_V2_FILTER_MIN_CONFIRMED` 3 (section 6);
- `DET_V3_PARTIAL_DIM`: the partial fit's second chance on a dim ring, the indoor dim-light failure (section 11);
- four arms for the bad fits the rendered racing line showed (section 13): `DET_V3_LOOSE_FIT_YIELDS` (a loose
  classical corner fit yields its blob to v2's trusted fit), `DET_V3_PARTIAL_UPRIGHT` (the partial's vertical
  from the attitude, under `--gate-upright level` only), `DET_V3_SUBSET_CENTRE` (a clipped gate's bearing from
  its shape) and `DET_V3_PARTIAL_EDGE_ENDS` (no partial fit whose edge runs past a member);
- `DET_V3_PARTIAL_RANGE_CONDITIONING`: a partial fit whose range sigma, from its own line errors, is past 5 % of the range goes
  out bearing-only (section 14).

The two keys stay only together with `DET_V3_PARTIAL_DIM`: without it, `DET_MERGE_IOU` 0.6 costs 0185~inA its only rescue (section 11).

**The evaluation set of record is indoor** (the competition venue is expected to be like 0185's): 0185 original and its eight blur levels under the window rule, 0185~inA / ~inB (the eval agent's indoor light presets), the nine indoor flights for the label objective, and the 0185 containment gate. The outdoor presets are a monitor row (section 10).

`DET_V3_UNION_ARMS` = `DET_V3_T_SEG_HYST_MIN_R=96`, the label sweep's one paying threshold move as an ADDITION to V1pV2, passes its bars. It is **not** in the default candidate: its gain sits on one flight and is not blur-correlated, and it costs x1.35 det_ms on every frame (section 7). Whether it earns a second profile is decided by the outdoor scoreboard (section 7).

**Since 2026-10-13 it is one switch on the board: `--gate-detector V3`** (section 12; the runbook is
[Fly the V3 detector](runbooks/fly-v3.md)). V3 is a named preset, `flight_client/detector_presets.py`,
which holds the arms' values once (five, and since section 13 four more): the worker runs mode V1pV2 with them, an explicit run-yaml
`params:` value still wins, PREFLIGHT prints the arms and `meta.json` records each with the source
`derived: --gate-detector V3`. `runs/candidates/v3.yaml` is now just `gate_detector: V3`. It is not a
default: every arm stays off in `flight_client/params.yaml`, and V1pV2 stays the board's option default.
**The owner decides defaults**: since 2026-11-11 the default profile `runs/course.yaml` flies V3, with se3 in RATE.

Use it like this:

```
ros2 launch aigp_nodes drone.launch.py run:=runs/v3.yaml                           # on the board (launch: detector_mode: v3; docs/runbooks/use-gsc.md, "Flying another detector")
python3 tools/replay/run.py one replay gollum_0185 --out DIR --extra-args "--gate-detector V3"
python3 tools/replay/v1pv2_frames.py gollum/0185_auto --out DIR --gate-detector V3
```

**Left out, with the reason:**

| arm | why it is not in the candidate | where |
|---|---|---|
| `DET_V3_REFINE_LINEAR` | 985 containment violations (bar 0). The shift is real but 0.01-0.05 px. | V3_XRAY.md 5b |
| `DET_V3_XR_*` | Containment 0, but no scoreboard number moves past its noise. | V3_XRAY.md 3 |
| a verdict chroma arm | It would buy at most 1 gate on the presets, so it was not built. | V3_XRAY.md 5f |
| a blur arm | The blur ladder below loses no gate, through k4t2. | section 4 |
| `DET_V3_NF_PAD_SUPPRESS` | Not yet in the C++ `FrameDriver`, which is a precondition for flight. On 0185 the flight is unchanged; on the sweep sessions FP/frame goes 0.630 -> 0.243. **One known miss: 0133 frame 927**, a real gate's top bar across the bottom of the frame (two unranged partials), withheld. | section 4b |

How every number here was taken:

- **Containment** is always A = V1pV2 (V3 OFF) and B = the arm, on the same pixels and joined to the same replay (`check_off4`, the OFF replay of 0185). The bar is 0.
- **Gates kept** counts the gates that OFF on the original frames published as `matched`, on the frames the variant holds. A gate is kept when the variant publishes on it (IoU > 0.5).
- **The 0185 scoreboard is compared over `[takeoff, t_last_off]`** (ruling 2026-10-10), where `t_last_off` is the OFF run's last accepted fix in flight: 255.99 s. Accepted fixes/s, time lost > 3 s and cross-track are read over that window for OFF and the arm alike.
  - Why OFF's last fix and not each run's own LAND: 0185 ends in a dead-reckoned drift. No fix is accepted after 255.99 s; the track is lost > 3 s from 258.95 s and reaches the 4 m corridor, which lands it. Nothing the detector does after its last fix can change that drift. An arm that moves the state by centimetres 100 s earlier moves the LAND by ±0.5 s, and a window that ends at each run's own LAND counts, or drops, that half second of drifting at 4 m off the path.
  - Why not the minimum of the two runs' last fixes: an arm whose own fixes stop EARLIER than OFF's has lost late fixes. That is a regression, and inside OFF's window it shows up as lost time.
  - **The post-fix drift is a monitor line, never a bar:** LAND time, |cross-track| at LAND, and its maximum after the window.
- **V3 OFF against V1pV2 is not a row.** With every arm off the stack is V1pV2, byte for byte: `run.py check gollum_0185` is SAME, the last check at `e6f3f56` (off14).

## 1. On the original 0185 (the combined measurement)

Full 0185, 4965 adapter frames, each arm joined to its own replay for map_status:

| | OFF (V1pV2) | chroma (cheap) | guard fix | **candidate** (chroma + guard) | bar |
|---|---|---|---|---|---|
| containment vs OFF, same replay | - | **0** | 1 | **1** | 0 |
| extra publications | - | 47 | 73 | 120 | |
| no_match / frame, own replay | 0.0798 | 0.0816 (+0.0018) | 0.0810 (+0.0012) | **0.0838 (+0.0040)** | <= +0.01 |
| accepted fixes in flight / s | 44.56 | 44.65 | 44.88 | **44.96** | |
| time lost > 3 s in flight | 6.3 s | 6.3 s | 5.7 s | **5.7 s** | |
| cross-track p95 | 0.992 m | 0.991 m | 0.943 m | **0.942 m** | |
| final s / crossings | 206.2 / 16 | 206.1 / 16 | 207.5 / 16 | **207.5 / 16** | |
| adapter join to own replay, unjoined | 0 | 0 | 0 | 0 | 0 |

**The one violation is the guard fix's, and it is a consolidation, not a lost gate.** It is frame 1856. There, OFF publishes two v2 representations of one blob: 7.3 m `pose_untrusted` and 9.2 m `no_colour_stats`. With the fix the 9.2 m one passes and the publish gate keeps one per blob, so A's second row has no partner.

The same pattern explains every guard-fix violation on the variants below. Each was checked with `guard_miss.py`: A had two rows on that blob and B covers it with one. The one exception is outD's single `reproj`, a classical row on frame 2582, which B still publishes. **The chroma arm alone has 0 violations on every set measured here.**

### Re-read over [takeoff, OFF's last fix]

The table above ends each run at its own LAND, and **that was wrong for every row that lands at a different time.** Re-read under the rule above (scratchpad `score.py OFF ARM...`):

| arm | fixes/s (OFF 47.34) | lost > 3 s (OFF 0.00) | max gap (OFF 1.42 s) | cross-track p95 / max (OFF 0.483 / 1.540 m) | crossings | drift monitor: LAND, \|xt\| at LAND |
|---|---|---|---|---|---|---|
| OFF | 47.34 | 0.00 s | 1.42 s | 0.483 / 1.540 | 16 | 265.29, 4.01 m |
| chroma (cheap) | **47.43** | 0.00 s | 1.42 s | 0.483 / 1.540 | 16 | 265.27, 4.01 m |
| guard fix | **47.50** | 0.00 s | 1.42 s | 0.483 / 1.541 | 16 | 264.69, 4.02 m |
| candidate (chroma + guard) | **47.58** | 0.00 s | 1.42 s | 0.483 / 1.541 | 16 | 264.67, 4.00 m |
| pad arm (section 4b) | 47.34 | 0.00 s | 1.42 s | 0.483 / 1.540 | 16 | 265.29, 4.01 m |
| union HYST_MIN_R 96 (section 7) | **48.01** | 0.00 s | 1.42 s | 0.483 / 1.540 | 16 | 265.81, 4.02 m |
| union OPENING_MIN_FRAC 0.06 (off, marginal) | 47.34 | 0.00 s | 1.42 s | 0.483 / 1.540 | 16 | 265.29, 4.01 m |

Every arm's last accepted fix is at 255.99 s, the same as OFF's. All are equal or better. The 1 mm on the guard fix's maximum is the one difference, and it is not a bar line.

**Correction to the table above, and to the claim this document made before:** the guard fix's and the candidate's "lost > 3 s 6.3 -> 5.7 s, cross-track p95 0.992 -> 0.943 / 0.942 m" was **not an improvement. It was the window.** Both land 0.60-0.62 s earlier than OFF, so their own windows dropped the last 0.6 s of OFF's post-fix drift at ~4 m off the path, where the lost counter runs and the cross-track is largest. Under the rule above, their lost time and p95 equal OFF's. What they really change is fixes/s, +0.16 and +0.24.

Union HYST_MIN_R 96 shows the same effect in the other direction. Read to its own LAND, 0.52 s later, it looked like 6.3 -> 6.9 s lost and p95 0.992 -> 1.037 m. Under the rule, both are equal.

The candidate's extras on its own replay are 63 matched, 15 no_match, 14 duplicate, 13 bearing, 13 normal_tilted and 2 ambiguous.

## 2. Latency: the chroma arm made cheap

The bar is **<= +5 ms det_ms median on the laptop, side by side under the same load, with the preset gates kept within 1 of the measured C7 arm.** The measured C7 arm ran a full second segmentation on every frame and extracted every chroma candidate that was not identical to a flown one. Its cost was det_ms p50 33.8 -> 50.5 ms.

What changed (`e6f3f56`; `SegmentConfig::chroma_*` in `gate_v2_core.hpp`, `PipelineV2::segment` / `corners_of`):

1. **A frame gate, `chroma_gain_min` 0.6.**
   - The second segmentation runs only when the chroma test adds at least 0.6 x a strong component's own pixel count, inside that component's bbox grown by half its size.
   - Only pixels NEW to the flown weak test are counted: not strong, and not already passing `dom8 >= margin, R >= min_r, chroma`.
   - The count is read on a half-resolution grid.
   - The gate alone costs about nothing: the interleaved bench with the gate never passing is within 0.3 ms of OFF.
2. **`v3_chroma_new`.** A frame that passes the gate computes its chroma pixels once and hands them to the chroma hysteresis. `weak3 | new` is exactly `add_shaded_chroma`'s bytes.
3. **`chroma_changed_only`.**
   - The chroma mask holds the flown one, so equal pixel counts mean the masks are equal, and then nothing is added.
   - Otherwise only the components that hold a new pixel are segmented (`Segmenter::segment_from_mask`).
   - On the preset samples this is behaviour-identical to segmenting the whole mask (150 / 147 / 168 / 148 either way).
4. **`chroma_max_candidates` 3** per frame, largest first.
5. **The chroma pass runs on the segmenter's pool**, the frame-pipelining thread. Running it on the corner pool raced the previous frame's extraction and killed a replay worker.

`Segmenter::segment_gates` was split into `hysteresis_mask` + `segment_from_mask`. That split is a pure move, and arm off is SAME.

Measured: full 0185 through the adapter, `det_ms` per frame (wall, classical + v2 + merge), two processes side by side. Run-to-run noise between two identical OFF runs is 0.2 ms at the median (off9 / off9b, off10 / off10b).

| arm | det_ms p50 | p90 | p99 | delta p50 | under load |
|---|---|---|---|---|---|
| OFF / C7 (the first arm) | 33.8 / 50.5 | 54.9 / 73.9 | 79.1 / 108.7 | **+16.7** | 2-way |
| OFF / cheap, gate 0.3 (`e6f3f56`^) | 33.8 / 39.9 | 60.1 / 69.5 | 94.2 / 113.9 | +6.1 | 2-way |
| OFF / **cheap, gate 0.6, half-res gate (`e6f3f56`)** | 41.5 / 48.8 | 71.7 / 89.7 | 123.7 / 146.6 | **+7.3** (x 1.18) | 2-way, the machine shared |
| OFF / **candidate** (cheap chroma + guard fix) | 30.9 / 35.5 | 51.5 / 59.7 | 71.5 / 94.9 | **+4.6** (x 1.15) | 2-way, the machine lighter |

**The +5 ms bar is met on one run and missed on two.** The arm costs x 1.15-1.18 of OFF, so the absolute delta scales with the machine load. The candidate pair at an OFF median of 30.9 ms gives +4.6 (inside the bar). The chroma-only pairs at 41.5 and 44.7 ms give +7.3 and +7.5 (outside it). At the 33.8 ms OFF median of the C7 measurement, x 1.15-1.18 is +5.1 to +6.1: **on the bar, not clearly under it.** The gate removes the cost on frames where the chroma test adds nothing (the interleaved v2-only bench: +0.4 ms at gate 1.0, +1.8 at 0.6, +7.4 at 0.3). What is left is the frames that pass the gate, which on 0185 is often: indoors the venue's shaded red sits next to strong components.

On a frame that passes the gate (single-core profile, every 15th frame of the span), the added time is:

- about 3 ms in segmentation: the chroma hysteresis and the components of the changed mask;
- under 1 ms in the corner stage: about 0.3 extra extractions per frame.

**The rejected cheaper designs, each measured:**

| design | gates lost on the samples (C7: outA 151, outD 148) | latency |
|---|---|---|
| gate 1.0 | outA -3, outD -2 | +0.4 ms |
| extraction deferred until the flown candidate failed (proxy: no trusted pose on the blob) | outA -9 (lost at localize) | still +27 % |
| chroma pixels only inside the gate's boxes | outA -8, outD -13 (outdoors the strong mask is too starved to place the boxes) | no gain |
| cap 2 | outA -7 | |

Owner's options:

- (a) take the +7 ms;
- (b) gate 1.0, which costs 3 gates on outA and 2 on outD in the samples (`-- --param DET_V3_SEG_CHROMA_GAIN_MIN=1`);
- (c) the arm off indoors.

The CUDA dense stage was not tried for the chroma pass.

## 3. The outdoor presets

Each row comes from a named set: OFF -> chroma -> chroma + guard fix, gates kept (share), then the losses of the chroma arm by stage.

**Primary: `0185_auto~out{A,B,C,D}_t300_labels`.** These are 300 frames stratified over the eval span (30 per tenth), with rings from the 0185 labels (`Sulimo-photo`). The frames are not consecutive, so the localize filter's 2-of-10 persistence runs on a broken sequence. Containment is against OFF on the same set.

| set | gates kept OFF -> chroma -> + guard | published / frame (OFF -> candidate) | matched share | chroma: lost at mask+segment / corners / verdict / localize | containment chroma / + guard (extras) |
|---|---|---|---|---|---|
| outA_t300_labels | 225 -> **297** -> 297 / 326 (69 -> 91 %) | 1.91 -> 2.33 | 43.9 -> 47.9 % | 1 / 6 / 10 / 12 | 0 / 0 (119 / 126) |
| outB_t300_labels | 278 -> 278 -> 280 / 326 (85 -> 86 %) | 1.88 -> 1.92 | 55.5 % | 7 / 15 / 15 / 11 | 0 / 1 (0 / 14) |
| outC_t300_labels | 324 -> 325 -> 325 / 326 | 2.24 -> 2.27 | 55.1 -> 54.5 % | 0 / 1 / 0 / 0 | 0 / 0 (7 / 10) |
| outD_t300_labels | 126 -> **186** -> 186 / 326 (39 -> 57 %) | 2.01 -> 2.69 | 22.2 -> 24.5 % | 3 / 28 / 30 / 79 | 0 / 0 (203 / 205) |

**Full span, `0185_auto~out{A,B,C,D}` (4534 frames, detector-proxy rings).** These sets have since been deleted for regeneration, so these rows cannot be re-run from disk. They are kept because persistence is read properly here, on consecutive frames. The columns are OFF -> C7 (the measured first arm) -> cheap chroma -> cheap chroma + guard:

| set | gates kept (of 5009) | chroma (cheap): lost at mask+segment / corners / verdict / localize | containment cheap / + guard |
|---|---|---|---|
| outA | 3339 -> 4544 -> **4473** -> 4475 (67 -> 89 %) | 41 / 123 / 147 / 225 | 0 / 2 |
| outB | 4176 -> 4208 -> 4189 -> 4193 (83 -> 84 %) | 91 / 236 / 312 / 181 | 0 / 10 |
| outC | 4972 -> 4986 -> 4983 -> 4983 (99 %) | 0 / 13 / 3 / 10 | 0 / 4 |
| outD | 2034 -> (not run) -> **2950** -> 2950 (41 -> 59 %) | 54 / 388 / 502 / 1113 | 0 / 3 |

**Sample, `0185_auto~out{A,B,C,D}_sample`** (166 frames, kept for continuity with V3_XRAY.md 5f). Gates kept by the cheap arm against C7: outA 150 / 151, outB 147 / 148, outC 168 / 168, outD 147 / 148. That is within 1 gate on every set.

**Where outdoor gates still die.**

- On outA the cheap arm's losses split about evenly over corners, verdict and localize. On the full span the verdict losses are `no_hole` 120 and `printed_on_red` 22. The localize losses are `no_pose` 152, `pose_untrusted` 21 and `persistence` 5.
- outD stays the hard set (57-59 %). Most of its remaining losses are at localize.
- outB is not shading: EV -0.5..+0.5, and no arm moves it.

## 4. The blur ladder (absolute exposure), the blur-arm decision

The sets are `external-training-data/.../variants/0185_auto~k{1,2,4}t2`, each 4534 frames (camera frames 461-4994, the fed set), with `variant.json` checked. Each level is k x the flown motion over a 2 ms exposure; k4t2 is about 6 m/s. Smear on the gates, per the generator, p50/p90: 0.38/1.64, 0.77/3.29 and 1.54/6.58 px. `~k3t2` was not generated (disk full), and `~k4t1` / `~k4t0.5` are partial, so none of those three was read.

How the columns were measured:

- **Corner shift** is against OFF's corners on the original at the same `camera_frame`, published sightings paired by IoU > 0.7. It covers v2's confirmed `uv8` and the classical `corners4`, in full-resolution px.
- **The window question** applies to the lost gates. The question is whether that frame's `L_max_px` (halved to the 960 tap) exceeds the refiner's capture half-width, `clamp(0.02 arm, 8, 24)` tap px.

| level | gates kept OFF / chroma / + guard (of 5009) | published / frame (OFF / candidate) | matched share | corner shift vs original, median / p90 | lost (OFF): verdict / localize | L_max tap px p50 / p90 / max | lost gates with L > half_w | containment chroma / + guard |
|---|---|---|---|---|---|---|---|---|
| k1t2 | 5005 / 5006 / 5006 | 2.32 / 2.35 | 55.5 % | 0.048 / 0.540 | 2 / 2 | 0.47 / 1.48 / 9.6 | 0 of 4 | 0 / 3 |
| k2t2 | 5006 / 5007 / 5007 | 2.31 / 2.34 | 55.7 % | 0.067 / 0.851 | 1 / 2 | 0.93 / 2.96 / 19.2 | 0 of 3 | 0 / 1 |
| k4t2 | 5005 / 5006 / 5006 | 2.30 / 2.33 | 55.8 % | 0.117 / 1.401 | 2 / 2 | 1.87 / 5.91 / 38.4 | 1 of 4 | 0 / 1 |

**Decision: no blur arm.**

- Up to about 6 m/s at a 2 ms exposure, V1pV2 keeps 5005 of 5009 gates, and the same 3-4 gates are lost at every level: `printed_on_red` at the verdict, plus one `no_pose`.
- The refiner's window question does not arise. Only one lost gate, at k4t2, sits in a frame whose maximum smear exceeds the window.
- Blur moves the corners (p90 0.54 -> 1.40 px across the ladder) rather than losing them. That is a PnP noise question for the estimator, not a detection one.
- The chroma arm is neutral under blur: +1 gate, containment 0. The guard fix's 1-3 violations are the same 1853-1857 consolidation as on the original.

The superseded k x 0.1 ms set (`~k2`, `~k3`, `~k4`, `~t2ms`, 301 frames) said the same: 245 / 245 everywhere.

## 4b. Near-field pad suppression (`DET_V3_NF_PAD_SUPPRESS`)

**This arm is NOT in the candidate.** It is off by default, and there is a precondition before any flight.

### What it is for

The label sweep's baseline (A0, section 6) found the classical near-field modes publishing a gate on the floor: hsv+centroid, hsv+nf-strip-beam and hsv+nf-pair rows on the red start pad, the AI-GP floor mat or the tarp in the bottom of the frame.

- Across all nine sweep sessions there are 0.63 such rows per all-labelled frame.
- The boxes are about 1700 x 100 px. 3715 of the 3734 judged FP rows lie in the lower half of the frame and reach its bottom edge.

### The rule

A near-field row is **withheld** (not published) when all of these hold:

- its box touches the bottom edge (within 0.5 % of H) and does not touch the top;
- its aspect w/h is >= 6;
- its height is <= 15 % of H;
- no other sighting on the frame is ranged under 3 m. A near-field row's own range does not count.

It is implemented in Python, `gate_detector.nf_pad_withheld`, called in observe_all's V1pV2 branch after the far bound. Both the Python path and the native (`--native det`) path go through it. No C++ changed.

**Precondition before any flight:** port the rule into the ROS node's C++ `FrameDriver` (`native/detector_v2/frame_driver.cpp`), which does not carry it.

The test is `flight_client/test_nf_pad_suppress.py`. It was broken on purpose (aspect 6 → 5, height 0.15 → 0.20, seed 3 → 2 m) and failed each time.

### What the rows cost the flight before the arm: nothing

On 0185's OFF baseline, joined to the OFF replay, there are 300 near-field rows with y2 >= 1000 px (1920 scale) and aspect > 6. **None was ever matched or used as a bearing.**

| map_status | rows |
|---|---|
| not_fed | 250 |
| no_match | 40 |
| not_offered | 8 |
| stale | 2 |
| matched or bearing | 0 |

### Containment rule, for this arm only

**This is the one place containment is defined on map-ACCEPTED rows (matched + bearing) instead of all rows.** The rows the arm withholds are, by the count above, rows the map never used.

How it was measured:

- The arm's adapter was joined to the OFF replay. The ordinary all-rows containment was run.
- Its violations were read by A's `map_status`.

Why not filter A's rows first? Restricting A's rows to the accepted ones BEFORE pairing changes `containment.pair`'s tie-break among identical boxes (a v2 row and a classical row on the same blob). That produced a spurious 265 `class` + 3 `gate` violations. Read on the full pairing, each accepted row pairs with its own twin.

### On 0185

| measure | OFF | pad arm | bar |
|---|---|---|---|
| `run.py check gollum_0185`, arm off | SAME | | SAME |
| containment on accepted rows | | **0** (all 300 strict violations are `missing`: not_fed 250, no_match 40, not_offered 8, stale 2; 0 extras) | 0 |
| mapgate rows | 10506 | 10464 (the 40 no_match + 2 stale are no longer offered) | |
| accepted, fixes/s | 7136, 44.56 | 7136, 44.56 | equal or better |
| lost > 3 s, cross-track p95 | 6.3 s, 0.992 m | 6.3 s, 0.992 m | equal or better |
| crossings | 16 | 16 | 16 |

The accepted mapgate rows and `course.csv` are byte-identical between the two replays (md5 of each). The flight is unchanged.

### On the nine label-sweep sessions

The arm was run against the A0 base, with the paired block bootstrap.

**Pooled:**

- FP/frame went from 0.630 to 0.243, and J from −61.67 to −23.01: ΔJ +38.65 [+32.80, +44.61].
- J without FP: ΔJr −0.00003 [−0.00009, 0.00000].
- The nf rows/frame monitor went from 0.397 to 0.175. Far rows/frame did not change (0.783).

**Per session:**

- On 0127, 0121, 0108 and 0124 FP went to 0.
- On 0129, 0128 and frodo_0167 FP went from 0.55–0.86 to under 0.008.
- On **0044** FP stayed at 0.475 → 0.474, and on **0133** at 0.727 → 0.702. Their floor rows fail the geometry: taller than 15 % of the frame, or not on the bottom edge. The rule as specified leaves them.

**Its one cost: 0133 frame 927.** A gate's top bar crosses the bottom of the frame there, labelled as two partial instances with no range. The withheld hsv+nf-corner-outer row was the only publication on them. Because a partial carries no range, the < 3 m seed test cannot see it.

All-rows containment against the base is `missing` only:

| session | missing | session | missing |
|---|---|---|---|
| 0044 | 17 | 0128 | 395 |
| 0127 | 307 | 0121 | 456 |
| 0133 | 33 | frodo_0167 | 407 |
| 0129 | 433 | 0108 | 505 |
| | | 0124 | 397 |

There are 0 class violations and 0 reproj violations. On these sessions there is no replay to tell which of the withheld rows the map would have used.

## 7. The union arm (`DET_V3_UNION_ARMS`): stage 2 of the label sweep

### Why an addition

A moved shared threshold is a trade, so it cannot replace a flown one. SEG_HYST_MIN_R 80 -> 96 was the sweep's best config, with ΔJr +0.0104 [+0.0038, +0.0184]. But it had 395 binding_tp violations, and at label level it lost 169 instances and 517 corners@6 while gaining 408 instances and 1077 corners@6. As an ADDITION it keeps what V1pV2 finds and adds what the moved threshold finds.

### What it is

- Each arm is the flown `SegmentConfig` with DET_V3_T_SEG_* fields moved.
- It runs in `PipelineV2::union_stage`, after the flown candidates' corners on the same frame.
- It segments the flown strong mask again and appends the candidates that are not pixel-identical to one already in the list, tagged kV3UNION.
- These candidates are extracted outside the flown cap and budget, at most `DET_V3_UNION_MAX_CANDIDATES` (3) a frame, largest first.
- They have their own localize filter, and are published only where no published flown v2 sighting has IoU > merge_iou with them.
- `gate_detector.union_dedup` then applies the final rule on observe_all's merged list: a union row is dropped on IoU > 0.3 with any V1pV2 row, or when its centre lies inside one.
- The Python reference mirrors the publish side only, as it does for the chroma arm.
- Arm off: `run.py check gollum_0185` SAME (uoff, uoff2, uoff3).
- Moving the arm from `segment()` into `union_stage` is bit-identical with the arm on: 0044 frames 0-1500, 20578 rows identical.

### The dedup rule, chosen offline

| arm | dedup | rows added | ΔJr [paired CI] | instances lost / gained | corners@6 lost / gained | FP/frame added (bar +0.005) |
|---|---|---|---|---|---|---|
| HYST_MIN_R 96 | IoU 0.5 | 891 (657 on 0044) | +0.0155 [+0.0094, +0.0232] | 0 / 408 | 0 / 788 | +0.0008 |
| HYST_MIN_R 96 | **IoU > 0.3 or centre inside** | 747 | +0.0142 [+0.0080, +0.0217] | 0 / 405 | 0 / 687 | +0.0003 |
| OPENING_MIN_FRAC 0.06 | IoU > 0.3 or centre inside | 23 | +0.0008 [+0.0003, +0.0013] | 0 / 35 | 0 / 24 | 0 |

The stricter rule's ΔJr lies inside the IoU-0.5 rule's CI, so the stricter rule ships.

OPENING_MIN_FRAC 0.06 survives the stricter rule with a lower bound above 0, but it is marginal. On 0185 it publishes 2 rows and accepts none; the scoreboard is identical to OFF. It is implemented and off.

### In the detector, on the nine flights (strict dedup, cap 3)

| measure | value | bar |
|---|---|---|
| ΔJr [paired CI] | **+0.0148 [+0.0089, +0.0224]** (offline: +0.0142 [+0.0080, +0.0217]) | lower bound > 0 |
| ΔJ | −0.0189 [−0.0761, +0.0187] | |
| ΔC6 / ΔC3 / ΔIR | +0.0064 / +0.0056 / +0.0111 | |
| FP/frame added | +0.0003 | <= +0.005 |
| far rows/frame | 0.783 -> 0.837 | <= 0.861 |
| nf rows/frame | 0.397 -> 0.397 | <= 0.437 |
| union rows published | 769, of which 678 on 0044 | |
| instances lost / gained | 0 / 408 | |
| corners@6 lost / gained | 0 / 733 | |
| strict containment of V1pV2 | 0 violations on all nine flights | 0 |

### On 0185 (the rule of "How every number here was taken")

| measure | OFF | union | candidate + union | bar |
|---|---|---|---|---|
| fixes/s over [takeoff, 255.99] | 47.34 | 48.01 | 48.19 | equal or better |
| lost > 3 s | 0.00 s | 0.00 s | 0.00 s | equal or better |
| cross-track p95 | 0.483 m | 0.483 m | 0.482 m | equal or better |
| crossings | 16 | 16 | 16 | 16 |
| containment on map-accepted rows (OFF replay) | | 0 | 0 | 0 |
| all-rows containment | | 0 violations, 142 extras | 1 `missing` (the guard fix's consolidation), 251 extras | reported |
| drift monitor: LAND, \|xt\| at LAND | 265.29, 4.01 m | 265.81, 4.02 m | 264.53, 4.00 m | monitor |

Of the union arm's 142 published rows on 0185, 87 were accepted by the map (81 bearing, 6 matched). Every one of the 87 went to a gate that OFF also accepted within 1 s. Their NIS sits inside the population: bearing median 0.018 against 0.022; matched median 0.133, maximum 1.265 (p97 of all matched rows).

### The blur ladder (0185, `variant_io` at 960, OFF and union side by side, against labels_0185_auto)

| level | mkv sha256 | IR off -> union | C6 off -> union | instances lost / gained | corners@6 lost / gained | FP/frame off -> union | union rows | strict containment |
|---|---|---|---|---|---|---|---|---|
| k1t2 | 3b7c41e09db0... | 0.9099 -> 0.9162 | 0.5295 -> 0.5333 | 0 / 75 | 0 / 143 | 0.0649 -> 0.0663 | 108 | 0 |
| k2t2 | df6474607538... | 0.9106 -> 0.9154 | 0.5289 -> 0.5320 | 0 / 57 | 0 / 116 | 0.0649 -> 0.0656 | 92 | 0 |
| k3t2 | 116fee80a488... | 0.9091 -> 0.9143 | 0.5285 -> 0.5317 | 0 / 62 | 0 / 121 | 0.0635 -> 0.0649 | 101 | 0 |
| k4t2 | cebc84f6411c... | 0.9082 -> 0.9140 | 0.5316 -> 0.5350 | 0 / 70 | 0 / 128 | 0.0649 -> 0.0663 | 115 | 0 |
| k4t1 | b73ddb4caa7b... | 0.9100 -> 0.9160 | 0.5311 -> 0.5346 | 0 / 72 | 0 / 130 | 0.0656 -> 0.0670 | 106 | 0 |
| k4t0.5 | 23a65f9c363f... | 0.9102 -> 0.9166 | 0.5301 -> 0.5345 | 0 / 77 | 0 / 164 | 0.0656 -> 0.0670 | 116 | 0 |

k2t2 is the 17:16 regeneration (variant.json sha e09a3c62...). Every full sha is recorded in the scratchpad's `lad_sha_<level>.txt`.

### Latency, and why it is not in the default candidate

det_ms p50, OFF -> arm, two processes side by side on the laptop:

| run | OFF -> arm | delta | ratio |
|---|---|---|---|
| 0185 full, union | 43.9 -> 59.3 | +15.4 | x1.35 |
| 0185 full, chroma + guard + union | 35.6 -> 54.5 | +18.9 | x1.53 |
| nine flights, frames 0-900 each, union | 31.5-43.1 -> 44.5-54.3 | +11.2 to +14.6 | x1.26-1.46 |
| the six ladder levels, union | | +13.6 to +23.1 | x1.33-1.37 |

Where the time goes (native profiler, thread CPU):

- +11.6 ms in the second segmentation (a full hysteresis + components pass);
- +2.4 extractions a frame (+1.0 at cap 1).

**The frames gate tried, and why it failed.**

`DET_V3_UNION_GATE_W_PX` (default 0 = ungated) runs the arm only on frames whose median gate-edge width exceeds a threshold, plus every second frame with no flown candidate. The width is edge_width.py's w_grad on the flown outer sides, in full-res px. It is implemented, records `union_w_px / union_nocand / union_fired` per frame, and stays off for two reasons:

- At the 960 tap the measurement cannot see sharp. 0185, whose effective exposure is < 0.1 ms, reads a median of 5.22 px against 3.2 at 1920, and 0044 reads lower (4.82). At 4.0 px the gate fires on 68 % of 0185 (target < 10 %) and 53 % of 0044.
- The arm's gains are not on high-width frames. On 0044, union rows per frame peak in the 4.3-4.6 px width decile and fall to 0.02-0.04 above 5.6. A threshold that fires on 15 % of 0044 keeps 3 % of its union rows.

Predictors from the flown corner stage were also tried: no trusted pose, verdict reject, fewer than 8 corners, each at an area floor. To keep 90 % of the gains, each fires on 64-99 % of frames.

The changed-components restriction (the chroma arm's pattern) was also tried and reverted. It saved nothing, because at min_r 96 nearly every component loses edge pixels. It was also not exact: 60 of 1500 frames differed.

**Ruling (2026-10-10):** the union arm stays implemented and selectable, ungated. It leaves the default candidate: its gain is +0.6 pp instance recall indoors, concentrated on one flight (0044) and not blur-correlated, and x1.35 is too much to carry on every frame. If the outdoor scoreboard shows it materially helps, it goes into `runs/candidates/v3_outdoor.yaml` = candidate + union. The two ways it can qualify are arming the pad where the candidate does not, or raising fixes/s by more than the chroma arm's own gain.

The Orin option is the CUDA dense stage for the arm's hysteresis. It is not built.

## 8. Outdoors: the candidate flies outA, where V1pV2 never takes off (a monitor since the indoor scope, section 10)

**The V3 candidate (chroma + guard fix) arms on outA and flies the whole course, with 16 crossings at 32.76 fixes/s. The flown V1pV2 never takes off there.**

The four outdoor photometric sets are 0185's own frames, relit: `Sulimo-photo/tools/learned/data/variants/0185_auto~out{A,B,C,D}`, variant_io form.

How each row was run:

- `v1pv2_frames.py --mode schedule --frames-fed tools/replay/data/gollum_0185.frames_fed.csv.gz --frames-dir <set>` with the config's `--param`s, then `tools/learned/eval/scoreboard.py --sightings`. This is the eval agent's pipeline.
- The replay runs the unchanged start_sequence on the detector's own schedule.
- OFF is the eval agent's run of the same pipeline.
- "Pad sightings" counts the published rows between engage (104.4 s) and OFF's takeoff (106.99 s).
- Configs: `chroma` = `DET_V3_SEG_CHROMA`; `cand` = chroma + `DET_V3_FILTER_COLOUR_GUARD_FIX` (runs/candidates/v3.yaml); `candu` = cand + `DET_V3_UNION_ARMS=DET_V3_T_SEG_HYST_MIN_R=96`.
- Branch learned-detector-v3-union, dfa7a68.

| set | config | pad pitch / arms | fixes/s | nis p50 / p95 | longest gap between fixes (s) | cross-track p50 / p95 | crossings | pad sightings (rows / frames / near 3-12 m) | pad reproj / range median |
|---|---|---|---|---|---|---|---|---|---|
| outA | OFF | pitch FAIL spread 0.87; start pose FAIL D -1.32 M (LIMIT +-0.30); NO takeoff | nan | 0.267 / 4.58 | nan | nan / nan | 0 | 136 / 64 / 74 | 1.49 / 9.3 |
| outA | chroma | pitch OK +3.58, IQR 0.22; start pose FAIL D -0.60 M (LIMIT +-0.30); NO takeoff | nan | nan / nan | nan | nan / nan | nan | 159 / 64 / 88 | 1.45 / 9.0 |
| outA | cand | pitch OK +3.55, IQR 0.08; start pose OK N -0.75 E +1.03 D -0.09 m; TAKES OFF | 32.76 | 0.106 / 3.82 | 1.37 | 0.158 / 1.011 | 16 | 160 / 64 / 89 | 1.47 / 9.0 |
| outA | candu | pitch OK +3.55, IQR 0.08; start pose OK N -0.75 E +1.03 D -0.09 m; TAKES OFF | 33.08 | 0.105 / 3.73 | 1.37 | 0.159 / 1.010 | 16 | 162 / 64 / 89 | 1.49 / 9.1 |
| outB | OFF | pitch OK +3.42, IQR 0.09; start pose OK N -0.89 E +0.65 D -0.13 m; TAKES OFF | 30.27 | 0.249 / 4.14 | 1.53 | 0.216 / 1.077 | 16 | 169 / 64 / 124 | 1.24 / 8.6 |
| outB | chroma | pitch OK +3.42, IQR 0.09; start pose OK N -0.89 E +0.65 D -0.13 m; TAKES OFF | 30.36 | 0.248 / 4.11 | 1.53 | 0.216 / 1.077 | 16 | 169 / 64 / 124 | 1.24 / 8.6 |
| outB | cand | pitch OK +3.43, IQR 0.11; start pose OK N -1.11 E +0.23 D -0.11 m; TAKES OFF | 30.71 | 0.250 / 4.33 | 1.53 | 0.214 / 1.041 | 16 | 172 / 64 / 126 | 1.20 / 8.6 |
| outB | candu | pitch OK +3.43, IQR 0.11; start pose OK N -1.11 E +0.23 D -0.11 m; TAKES OFF | 31.02 | 0.248 / 4.28 | 1.53 | 0.214 / 1.017 | 16 | 173 / 64 / 126 | 1.20 / 8.6 |
| outC | OFF | pitch OK +3.49, IQR 0.06; start pose OK N -0.71 E +0.59 D -0.09 m; TAKES OFF | 41.51 | 0.048 / 1.25 | 1.43 | 0.154 / 1.096 | 16 | 177 / 64 / 64 | 0.79 / 8.2 |
| outC | chroma | pitch OK +3.49, IQR 0.06; start pose OK N -0.71 E +0.59 D -0.09 m; TAKES OFF | 41.64 | 0.048 / 1.33 | 1.43 | 0.153 / 1.097 | 16 | 177 / 64 / 64 | 0.79 / 8.2 |
| outC | cand | pitch OK +3.49, IQR 0.06; start pose OK N -0.71 E +0.59 D -0.09 m; TAKES OFF | 41.75 | 0.050 / 1.32 | 1.43 | 0.152 / 1.053 | 16 | 177 / 64 / 64 | 0.79 / 8.2 |
| outC | candu | pitch OK +3.49, IQR 0.06; start pose OK N -0.71 E +0.59 D -0.09 m; TAKES OFF | 41.94 | 0.050 / 1.32 | 1.43 | 0.152 / 1.054 | 16 | 177 / 64 / 64 | 0.79 / 8.2 |
| outD | OFF | pitch FAIL spread 3.59; start pose FAIL N -3.40 M (LIMIT -2.00); D -2.26 M (LIMIT +-0.30); NO takeoff | nan | 2.361 / 10.42 | nan | nan / nan | 0 | 155 / 64 / 91 | 2.89 / 9.3 |
| outD | chroma | pitch FAIL spread 2.13; start pose FAIL D -1.92 M (LIMIT +-0.30); NO takeoff | nan | nan / nan | nan | nan / nan | nan | 196 / 64 / 125 | 2.45 / 8.7 |
| outD | cand | pitch OK +3.40, IQR 0.20; start pose OK N -0.80 E -0.49 D -0.10 m; TAKES OFF | 1.83 | 0.356 / 7.20 | 0.63 | 28.061 / 28.061 | 0 | 196 / 64 / 125 | 2.45 / 8.7 |
| outD | candu | pitch OK +3.40, IQR 0.20; start pose OK N -0.80 E -0.49 D -0.10 m; TAKES OFF | 1.83 | 0.365 / 7.20 | 0.63 | 28.068 / 28.068 | 0 | 197 / 64 / 125 | 2.40 / 8.7 |

The indoor baseline is 42.89 fixes/s with 16 crossings.

**outA.**

- OFF fails both pad checks: camera-pitch spread 0.87° (limit 0.5°), and the start pose 1.32 m out in D.
- The chroma arm alone fixes the pitch, but the start pose is still 0.60 m out in D.
- **The guard fix brings D in limits** (−0.09 m). It lets through the gate-1 v2 sightings that the colour guard refused.
- So the candidate needs both arms to fly outA.

**outD.**

- The candidate passes both pad checks and takes off, where OFF and chroma alone do not.
- The hover then gets 299 accepted fixes in 20 s. In 108-118 s the map status reads normal_tilted 415, bearing 120, ambiguous 115, matched 25; indoors at the same time it reads 300 matched.
- The replay therefore holds HOVER for about 10 s past the recording's course start. Meanwhile the recorded airframe moves on, and at COURSE entry the replay is 28.1 m off the path and lands. That 28 m is the replay separating from the recording; the cause is fix starvation.
- **The mechanism (section 8b): the tilted gate-1 fits lose the bottom 74 px of the ring** (median; outer side 434 px at 1920). The bottom bar is in deep shadow: luma 8, red dominance 21. The warm-lit ground below it has red dominance 18, so on the channel both refiners and the mask use, the bottom edge has almost no contrast. In r/(r+g+b) it reads 0.90 against 0.50.

**outB and outC** fly as OFF does. The candidate adds +0.44 and +0.24 fixes/s, and the union arm a further +0.31 and +0.19.

**The union arm outdoors.** It arms nothing the candidate does not, and adds +0.3 fixes/s on outA, 0.0 on outD, +0.3 on outB and +0.2 on outC. **Ruled not material** (coordinator, 2026-10-10): a few tenths of a fix per second with nothing newly armed does not earn a second profile. The union arm stays implemented and selectable (`DET_V3_UNION_ARMS`), off by default; there is no `v3_outdoor.yaml`.

**What these presets are.** outA-D are SYNTHETIC illumination laid onto 0185's indoor frames (`Sulimo-photo`'s relighting: low sun, cast shadows across the bars, a warm ground). The geometry, motion and blur are indoor. How a real ring in real shadow reads -- the bottom bar's colour, the ground under it, the camera's auto-exposure -- is UNMEASURED until an outdoor recording exists; every outdoor number here is a statement about the presets.

### 8b. outD's tilted fits, against the labels

The window is 108-118 s, the hover facing gate 1 at about 8 m. Each fit is matched to the 0185 label instance on the same frame, outer corners within 150 px (the outD frames have 0185's own geometry). Residual = fit - label, in 1920 px.

| fits | n | outer TL | outer TR | outer BR | outer BL |
|---|---|---|---|---|---|
| normal_tilted | 110-116 | dy +3 (median \|r\| 10) | dy 0 (26) | **dy -84 (110)** | **dy -73 (77)** |
| matched (control) | 19 | within ~7 px | within ~7 px | within ~7 px | within ~7 px |

Bands 8 % of the gate's height, medians:

| band | tilted: Y | tilted: r - max(g,b) | tilted: r/(r+g+b) | matched: Y | matched: dom | matched: chroma |
|---|---|---|---|---|---|---|
| background above the top edge | 135 | -57 | 0.28 | 142 | -68 | 0.28 |
| top bar | 22 | 9 | 0.57 | 49 | 60 | 0.63 |
| bottom bar (the strip the tilted fits lose) | 8 | 21 | 0.90 | 18 | 45 | 0.87 |
| ground just below the bottom edge | 34 | 18 | 0.50 | 34 | 19 | 0.49 |

**It is not the luma-versus-chroma refiner mechanism.** The v2 refiner (corners_refine.cpp) and the classical one (observe.cpp:362) both already work on r - max(g, b). The failure is absolute red dominance collapsing with brightness in shadow, against a warm background of the same red dominance.

The arm this pointed to was built and measured in section 9 (`DET_V3_CREF`). It does not rescue outD.

**outD is closed as unrescued** (coordinator, 2026-10-10). Caveat: the preset leaves the ring at a median L of 13 and the shadowed bar at luma 8, a scene no auto-exposure would leave that dark. So the preset is harsher than a real low-sun pad, and no further arm is aimed at it until a real outdoor recording exists. The real-shadow behaviour is unmeasured.

Scripts: the scratchpad's `v3/tilt_an.py` and `v3/tilt_band.py`.

## 9. Chromaticity edge refinement (`DET_V3_CREF`): built, measured, not in the candidate

**What it is.** C++-only, with two switches, both off by default:

- `DET_V3_CREF_CHROMA_CANDS`: the chroma arm's own candidates. These are segmented on chromaticity, so they are now also refined on it.
- `DET_V3_CREF_FALLBACK`: a flown v2 fit whose normal is more than `DET_V3_CREF_TILT_DEG` (15 deg) off the image's vertical plane is extracted again with the same refiner.
  - The result is ADDED as a copy tagged `kV3CREF` only when the new normal is upright; the flown fit is untouched.
  - The copy goes through its own localize filter and is published only where no published sighting with an upright normal covers the blob.
  - With either switch on, a tilted flown copy of a blob no longer blocks the blob's chroma sighting.

How an edge is measured (`corners_refine.cpp` `refine_corner_edges` / `edge_crossings`; `gate_v2_core.hpp` `CornerConfig::refine_chroma*`):

- Every edge is also measured on r = R/(R+G+B). The R, max(G,B) and R+G+B planes are tone-linearised and box-averaged over 5 px.
- The chroma measurement is taken when R - max(G,B) finds no edge, or finds one more than 1 px further toward the red side. A shadow across the bar is an edge in R - max(G,B) *inside* the red, so that measurement can only err that way.
- The plateaus are judged in r: contrast = 255 dr >= `ref_min_contrast` 25.
- The red plateau must clear the chroma test's own noise floor, k^2 (aR + aM + 2b) / 25, using `SegmentConfig::chroma_noise_*`.
- The crossing is where R - tS = 0, with t the r of the plateaus' 50/50 mix. That is linear in the mix, so a blurred edge crosses at its middle. The half-level of r itself, the first version, put the synthetic scene's corners 2-3 px inward.
- The window is max(8, min(40, 0.25 x the edge)) tap px, sampled at its own spacing, and the crop is padded by 40 px.

**Arm off.** `run.py check gollum_0185` is SAME. `flight_client/test_cref.py` has 3 tests; the native one and the publish rule each failed when broken on purpose. Behaviour change only with a switch on.

**Synthetic outD scene** (`test_cref.py`: shaded bottom bar dom 21 / r 0.92 on warm ground dom 20 / r 0.46):

- The flown fit loses the bar: 48.6 / 54.6 px high at BR / BL, the same as outD.
- The chroma candidate's coarse quad is right, but its shaded corners are unconfirmed (vis 22112211).
- With `_CHROMA_CANDS` all eight corners are confirmed, and the outer corners are within 0.7 px of the truth.

**Measured** against the candidate (chroma + guard fix). `creff` = `_CHROMA_CANDS` + `_FALLBACK`.

| measurement | candidate | + CREF chroma cands | + fallback too | bar |
|---|---|---|---|---|
| outA fixes/s, crossings | 32.76, 16 | **33.87**, 16 | 33.89, 16 | unchanged or better |
| outB fixes/s, crossings | 30.71, 16 | 30.73, 16 | 30.75, 16 | unchanged or better |
| outC fixes/s, crossings | 41.75, 16 | 41.75, 16 | 41.76, 16 | unchanged or better |
| outD pad pitch IQR / fixes/s / crossings | 0.20 / 1.83 / 0 | 0.19 / 1.88 / 0 | 0.19 / 1.88 / 0 | |
| nine flights dJr vs the column to its left | - | **-0.0002 [-0.0006, +0.0000]** | +0.0001 [+0.0000, +0.0002] | lower bound >= 0 |
| nine flights FP / frame | 0.6303 | 0.6303 | 0.6303 | <= +0.005 |
| nine flights far / nf per frame | 0.7939 / 0.3972 | 0.7945 / 0.3972 | 0.7949 / 0.3972 | |
| nine flights strict containment vs the column to its left | - | reproj 64, class 5, missing 1 | 0 | |
| 0185 accepted-rows gate (full pairing) | 0 | 0 | not run | 0 |
| 0185 fixes/s over [takeoff, OFF's last fix], lost, p95 cross-track, crossings | 47.58, 0 s, 0.483 m, 16 | 47.61, 0 s, 0.480 m, 16 | not run | equal or better |
| det_ms p50, nine flights (not side by side: same load class, different times) | 30.3-41.7 | x0.98-1.08 | x1.02-1.17 | |

**Ruling applied: CREF chroma cands is NOT in the candidate.** Its nine-flight dJr lower bound is -0.0006, against a bar of >= 0. The changed chroma corners also move 70 published rows on the nine flights; they are re-refined, not lost.

The fallback is implemented and off. It adds 0.02 fixes/s at most, and it cannot rescue outD by construction: the flown mask is short by a whole bar width, and a refiner only moves an edge it can see from the coarse one.

**Why outD stays unrescued.**

- In the hover the chroma candidates' masks also stop short of the bottom edge: -28 / -16 px at 1920 with the arm, against -32 / -24 without it.
- On frame 639, instrumented, 8 of the 32 bottom-edge profiles cross. On the rest, the red plateau reads at or below the ground's r.
- The cause is not established. An "achromatic shadow band" was tested and does not separate outD: the bottom bar is r < 0.40 on 6.6 % of its pixels in outD, against 8.1 % in outA, which flies.
- Three variants did no better and were reverted: the red plateau just inside the edge, the redder half of the inner samples, and the outermost crossing.

## 10. The V3 candidate, final table

**Composition** (`runs/candidates/v3.yaml`): `DET_V3_SEG_CHROMA` (cheap gate, changed-components restriction, cap 3) + `DET_V3_FILTER_COLOUR_GUARD_FIX` + `DET_MERGE_IOU` 0.6 + `DET_V2_FILTER_MIN_CONFIRMED` 3 + `DET_V3_PARTIAL_DIM` (guards at their defaults). Available and off: `DET_V3_NF_PAD_SUPPRESS` (4b), `DET_V3_UNION_ARMS` (7), `DET_V3_CREF_*` (9, closed). Every arm is off in `params.yaml`; with all of them off `run.py check gollum_0185` is SAME (last at the merge `5a90deb`).

All 0185 numbers are over [takeoff, OFF's last fix] = [106.99, 255.99] s against the 0185 OFF reference; a run that stops early shows it as lost time inside that window. "9b fixes" = accepted map fixes on gate 9b with t_cap in 196-199 s, the pass under stacked gate 9.

| measurement | V1pV2 (OFF) | candidate | bar |
|---|---|---|---|
| **0185** accepted-rows containment (full pairing) | - | **0** | 0 |
| 0185 fixes/s, lost (> 3 s), p95 cross-track, crossings | 47.34, 0 s, 0.483 m, 16 | **47.72**, 0 s, 0.485 m, 16 | equal or better (the +2 mm ruled noise) |
| 0185 drift monitor (never a bar): LAND, \|cross-track\| at LAND | 265.29 s, 4.01 m | 264.69 s, 4.00 m | |
| **blur ladder**, fixes/s / p95, each level against its own OFF | k1t2 47.48 / 0.485, k2t2 47.56 / 0.480, k2t5 47.42 / 0.480, k3t2 47.50 / 0.464, k4t0.5 47.40 / 0.489, k4t1 47.62 / 0.482, k4t2 47.52 / 0.479, k4t5 46.95 / 0.469 | 47.88 / 0.464, 47.93 / 0.468, 47.74 / 0.471, 47.87 / 0.463, 47.80 / 0.469, 47.99 / 0.463, 47.92 / 0.478, 47.18 / 0.453; 16 crossings each | equal or better |
| **0185~inA** (one stop darker, warm lights): end state | lands at 202.63 s, s 109.4, 27.55 fixes/s, 9 crossings | **completes**: s 209.0, 44.60 fixes/s, 16 crossings, p95 0.623 m | completes |
| inA margin: 9b fixes in 196-199 s (partial) | **3** (0) | **48** (41); the original has 63 (38) | partials restored, normals within 10 deg |
| 0185~inB (bright) | unchanged from the original (the eval agent's run) | 48.12 fixes/s, p95 0.502 m, 16 crossings, 67 9b fixes | |
| **nine flights** dJr, board-gated labels | - | **+0.0100 [+0.0071, +0.0130]** | lower bound > 0 |
| nine flights dJ | - | -0.0069 [-0.0428, +0.0124] | |
| nine flights C6 / C3 / IR | 0.5948 / 0.5201 / 0.9543 | 0.6012 / 0.5257 / 0.9558 | |
| nine flights FP / frame | 0.6310 | 0.6311 (+1 row: 0044 f2447, a fragment fit chroma + guard adds) | <= +0.005 |
| nine flights far / nf per frame | 0.7830 / 0.3972 | 0.8017 / 0.3972 | far <= 1.1 x |
| **latency**, det_ms p50, laptop, side by side | - | chroma arm +4.6 / +7.3 / +7.5 ms by load, x1.15-1.18; the two keys and partial-dim not measured side by side | +5 ms |
| outdoor presets (a monitor row, no longer a bar) | outA no takeoff | outA takes off, 32.76 fixes/s, 16 crossings (chroma + guard) | |

The outdoor presets are no longer a bar because the competition is expected indoors, in a venue like 0185's; they stay as a monitor of the chroma arm's shaded-ring behaviour (section 8), measured on chroma + guard and not re-run on the final candidate.

**What V3 buys indoors, in plain units** (the whole candidate against V1pV2):

- nine flights (board-gated labels): corner recall at 6 px **+0.64 percentage points** (59.48 -> 60.12 %), at 3 px +0.56 pp, instance recall **+0.15 pp** (95.43 -> 95.58 %), at +1 FP row in about 150k published;
- 0185 original: **+0.38 fixes/s** (+0.8 %), p95 cross-track unchanged (0.483 -> 0.485 m); the blur ladder +0.22 to +0.47 fixes/s, p95 equal or better on all eight levels;
- 0185 one stop darker under warm lights (inA): **V1pV2 lands at gate 9, the candidate completes the course**, on 48 fixes at 9b against V1pV2's 3.

**My reading:** on the recorded indoor flights and their blur ladder the classical path is **near its ceiling on these labels**: the candidate moves recall by tenths of a percentage point and fixes/s by under 1 %, which is not "vastly better". Where it does change the outcome is a lighting shift: the dim-light case (inA) goes from a landing at gate 9 to a completed course. That gain is one failure mode, measured on one synthetic preset of one flight; a real dim recording would be the test of it.

**Reading the rest of the table.**

- nine-flight strict containment: 15 `missing` (0044 14, 0129 1) and 572 extras against V1pV2. The missing are the guard fix's two-rows-one-blob consolidation (section 1), 0044 f2215's partial replacing a v2 row (section 11), and MERGE_IOU's known row.
- `DET_V3_PARTIAL_DIM` on the nine flights: one row changes (0044 f2215), no FP; ΔJr -1.3e-5 [-4.2e-5, 0] on the gated labels (-1.3e-5 [-4.1e-5, 0] before). **The >= 0 bar on the lower bound is missed by that one row** (a partial with no corners replacing a v2 row with corners) **and accepted on the owner's ruling**, not passed.
- **Latency is the laptop's; the Orin bench decides.** The owner's three options for the chroma arm (section 2) are unchanged: (a) take the +7 ms; (b) gate 1.0 (`-- --param DET_V3_SEG_CHROMA_GAIN_MIN=1`), at 3 gates on outA and 2 on outD in the samples; (c) the arm off indoors. Indoors the chroma arm's value is its share of the nine-flight gain (dJr +0.0063 of the +0.0100) and its pad behaviour; its inA rescue alone was thin (section 11). The laptop's x1.18 applied to the Orin's 28.7 / 36.8 / 44.8 ms is arithmetic, not a measurement.
- Labels: the board-gated sets, sha table in section 6. On them the chroma + guard part is dJr +0.0062 [+0.0040, +0.0090] and the two keys over it +0.0037 [+0.0024, +0.0051], as before to 0.0001.

## 11. The indoor failure mode: a dim ring at close range (`DET_V3_PARTIAL_DIM`)

**What fails.** 0185~inA is the eval agent's indoor dim preset: -1 EV, a 3200 K scene under AWB 4300-4700 K, noise gain 2. V1pV2 lands at 202.63 s at s 109.4. The run is decided in 3 s, 196-199 s, the pass under stacked gate 9: on the original the map accepts 63 fixes on 9b there, 38 of them the classical `partial` fit (close-range, clipped ring, METHOD 6.6); on inA V1pV2 gets 3 and no partial.

**Why, traced frame by frame** (camera frames 3213-3262, the Python reference; `scratchpad/v3/inA/trace_partial.py`):

- On the original the largest blob is the whole clipped ring; the opening region (~60k px) is bounded by the two members and the top bar, and `partial_lines` fits L, R, T.
- On inA the ring's lower half is missing from the red mask (bbox y2 436-521 instead of 540). The opening merges with the region outside the ring, which touches the side borders, so no opening region is bounded, only a B line fits and there is no partial fit.
- **The test that drops it is the mask's absolute floor `R >= 45`** (`_RED_DOM_MIN_R`, "reject near-black speckle"): it fails on 98-100 % of the ring pixels inA loses; the dominance >= 30 floor on 28-38 %. Those pixels are R 30-43 at dominance/R 0.76-0.97: chromatically the ring, only dim. Sheet `inA/lost.jpg`.
- The fits that replace the partials are fitted on the fragmented mask (a speckled ring, half the members): their normals are 37-42 deg off the reference's and most are `pose_untrusted` at reprojection 18-60 px.

**Why the chroma arm is not the dim-light answer.** Chroma + guard completes inA, but on **11 fixes at 9b in 196-199 s, none partial**, and `DET_MERGE_IOU` 0.6 alone takes it to 5 and a landing at 202.63 s (bisect: chroma + guard + `DET_V2_FILTER_MIN_CONFIRMED` 3 keeps 11 and completes). The rescue held only while the chroma same-blob test and the per-blob merge used the same IoU; the mechanism by which the flown v2 rows MERGE_IOU 0.6 lets through crowd the chroma rows out at 9b was not traced row by row.

**The arm.** Where the flown partial gives nothing on a big clipped largest blob (the flown call's own conditions), the frame's mask is widened by the dim saturated red its floors drop (R >= 20, R - max(G,B) >= 12 and >= 0.6 R), closed 5x5, its blobs are extracted the classical way and the same partial fit runs on them (`nf_feature` `partial-dim-<members>`, method `hsv+partial`). Two guards, both found on frames where the widened mask was wrong:

- **growth**: the widened largest blob must be >= 1.1x the flown one (`DET_V3_PARTIAL_DIM_GROW`). On the original the arm otherwise published 10 partials, about half wrong (edge-on gates, members of two gates, an 8.4 m "partial"): there the widened blob was x1.003-1.06, floor speckle closing pockets; on inA x1.12-3.1, a member restored (the smallest, inA f1832 at x1.12, is close to the bound);
- **axis**: the fit's gate normal within 30 deg of the camera axis (`DET_V3_PARTIAL_DIM_MAX_OFF_DEG`). It removed inB f3101, an oblique gate 56 deg off at r 1.33 m; inA's restored fits are at most 22.1 deg off.

C++ frame path (`FrameV1pV2::partial_dim`) and Python reference (`GateDetector.observe_partial_dim`) agree to repr on inA (41 rows). `test_partial_dim.py`: a synthetic half-dim ring (flown nothing, arm fits, C++ == Python), a bright ring (arm changes nothing), each guard broken on purpose in both halves. Commits `ab29904`, `d6e8089`, `c32e2c2`.

**Measured, the candidate with and without the arm** (frames whose published rows differ, the bar being zero outside the dim case except fits the flown partial missed, each listed):

| set | frames that change | what |
|---|---|---|
| 0185 original | **0** of 4388 | |
| inB | **0** of 4437 | |
| k1t2, k2t2, k3t2, k4t0.5, k4t1, k4t2 | 0 each | |
| k2t5 | 1 (f3236) | a partial at 1.48 m through gate 9b, normal 0-3 deg off axis, correct by eye |
| k4t5 | 2 (f3235, f3236) | the same pass, 1.51 / 1.48 m, correct by eye |
| nine flights | 1 (0044 f2215) | a partial at 2.97 m replacing a `v2+corners+mixed` row at 3.41 m on a labelled `partial` instance, 18.6 deg off axis: plausible by eye, not certain; no FP |
| inA | 44 | 3181-3228 (the gate-9 pass) and 1832-1834 (a second dim pass, r 1.45-1.54 m), correct by eye |

On inA: 48 fixes at 9b in 196-199 s, 41 partial, the 41 normals 0.1-2.7 deg from the reference's and ranges within 1-2 cm; 44.60 fixes/s, 16 crossings, s 209.0 (V1pV2 + the arm alone: 46 / 41, 43.40 fixes/s, 16 crossings, s 208.2). Sheets `inA/dimx.jpg`, `inA/dimy.jpg`, `inA/orig_dim.jpg` (the unguarded arm's original-frame fits).

**What it does not cover.** The mask floors are unchanged everywhere else, so a dim ring at range (not clipped, no partial) is untouched, and so is v2's own mask. The arm is measured on one synthetic preset of one flight; a real dim recording is the test of it. It is on the ROS node's flight path: the `FrameDriver` runs `FrameV1pV2::frame`, and its frame configuration is now the replay path's own (`gate_native.frame_config`, one copy, read by `tools/ros2/vision_cfg.build`). Its latency is not measured side by side; it runs only on frames where the flown partial failed on a big clipped blob.

## 12. Deployment: the switch, the parity proof and the replays

Branch `v3-deploy` (2026-10-13). The runbook is [Fly the V3 detector](runbooks/fly-v3.md). Nothing here has flown.

### The switch

`--gate-detector V3` (start_sequence's option, which `launch: detector_mode: v3` in a run file resolves to, or `gate_detector: V3` in an attempt; `runs/candidates/v3.yaml` is now exactly that line). `flight_client/detector_presets.py` holds the values once: `DET_V3_SEG_CHROMA`, `DET_V3_FILTER_COLOUR_GUARD_FIX`, `DET_MERGE_IOU` 0.6, `DET_V2_FILTER_MIN_CONFIRMED` 3, `DET_V3_PARTIAL_DIM` with `_GROW` 0.10 and `_MAX_OFF_DEG` 30 pinned.

- `seqlib.args._derive_params` resolves V3 to the base mode V1pV2 (`GATE_DETECTOR_MODE`, so the worker, the C++ frame and the ROS bundle run the mode they know) and applies the values with `params.setdefault` under `derived: --gate-detector V3`. An explicit `params:` in a run yaml beats them, and the record says so.
- Refused at parse time with the camera and `--native off`: the chroma segmentation is C++ only.
- PREFLIGHT prints `detector V3 = V1pV2 + ...`; the worker prints `V3 arms in the modules: ...` from what it loaded; the ROS node's info lines carry the second. Under V1pV2 at the defaults neither line is printed, so a V1pV2 run's record is the one 0185 made.
- `./run` (the Python launcher, removed 2026-12-08) printed the preset's values and md5-checked `detector_presets.py` and `params.yaml` on the board for a V3 run.
- `onboard/test_detector_presets.py` checks all of it by the numbers; it fails with the `setdefault` line removed (6 checks, checked).

### What the board runs, and which code paths V3 has to agree on

The board flies `start_sequence.py` with the detector in `onboard/vision_proc.py`'s process, `--native both`, and `--native-det off` (the default): **the Python orchestration** of the V1pV2 frame (`gate_detector.observe_all`, its merge, `observe_partial_dim`, the publish gate) **over the C++ stages** (classical cascade, v2 segmentation with the chroma arm, corners, verdict, the localize filter). `--native-det on` and the ROS node's `FrameDriver` run **the C++ frame** (`FrameV1pV2::frame`). The ROS graph has never flown a drone.

| arm | Python reference | C++ | the proof |
|---|---|---|---|
| `DET_V3_SEG_CHROMA` | none for the segmentation (the frozen Python segmenter has no chroma stage); the chroma rows' publish rule and same-blob test in `gate_detector` | `segment_v2.cpp`, `pipeline_v2.cpp`, `publish_v2.cpp`, `frame_v2.cpp` | Python orchestration = C++ frame on every frame of 0185 (below); the board's C++ segmentation is the only one |
| `DET_V3_FILTER_COLOUR_GUARD_FIX` | `gate_localize_filter_v2` (always skips a neutralised colour block) | `filter_v2.cpp` | `test_localize_filter_native.py`: 600 frames, 9524 candidates, C++ == Python with the fix at min confirmed 3 and 4; 48 frames differ without it |
| `DET_MERGE_IOU` 0.6 | `gate_detector._merge_v2_into` | `frame_v2.cpp` merge, `publish_v2` | frame test below |
| `DET_V2_FILTER_MIN_CONFIRMED` 3 | `LocalizeConfig.min_confirmed` | `filter_v2.cpp` | `test_localize_filter_native.py` (V3 case) |
| `DET_V3_PARTIAL_DIM` | `GateDetector.observe_partial_dim` | `FrameV1pV2::partial_dim` | `test_partial_dim.py` 4 passed; FrameDriver on 0185~inA 3211-3258: 168 sightings, 35 partial, ALL SAME |

**Found and fixed on the way (a C++ defect, V3 only):** the C++ frame's tall-blob rule iterated every v2 candidate, the Python's `_v2_frame_all` holds the flown ones only, so a chroma candidate could resolve a tall blob, or be one, in C++ alone. `test_detector_frame_native.py --gate-detector V3` over all of 0185: file frame 4426, a classical fit `tall blob: unresolved` in C++ against `far 69m >18m` in Python. `frame_v2.cpp` now skips the arms' candidates there, as its pair rule already did. After: **ALL SAME on every frame 0-4964 under V3**. With the arms off nothing changes.

The same test had a defect of its own: `CAP_PROP_POS_FRAMES` on this mkv lands on frame 0, so every `--start` compared frames from 0. It now decodes in order.

**Bit-identity at flight level** (WSL Ubuntu-22.04, system python3.10, numpy 1.21.5, OpenCV 4.5.4, `native/build.sh --cuda 0`, budgets off, the virtual clock):

| | result |
|---|---|
| `run.py check gollum_0185` (V1pV2), and with `--native-det` | SAME, SAME (before and after the C++ fix) |
| V3 replay of 0185, Python orchestration against C++ frame | identical, every file (`golden.compare` empty) |
| V3 replay before against after the C++ fix | identical (the frame it changes is not one the replay feeds) |
| FrameDriver against the replay path, V3: file frames 900-1199, 3150-3269, 4300-4499; inA 3211-3258 | ALL SAME (907 / 364 / 604 / 168 sightings) |
| V3 through the sightings pipeline (`v1pv2_frames --mode schedule` + `run.py --sightings`) against the direct replay | identical but the event file (the injection note), so the variant rows below are the replay's |

### The replays (the rule of "How every number here was taken": [takeoff, V1pV2's last accepted fix])

Window end 255.90 s on every set (V1pV2's own last fix on that set). "9b" = accepted fixes on gate 9b with t_cap in 196-199 s.

| set | config | fixes/s | lost > 3 s | max gap | cross-track p50 / p95 / max (m) | NIS p50 / p95 | 9b | crossings | final s | LAND, \|xt\| at LAND |
|---|---|---|---|---|---|---|---|---|---|---|
| 0185 | V1pV2 | 47.33 | 0 | 1.40 s | 0.142 / 0.484 / 1.540 | 0.05 / 1.55 | 63 | 16 | 206.2 | 265.29 s, 4.01 |
| 0185 | **V3** | **47.71** | 0 | 1.40 s | 0.143 / 0.485 / 1.540 | 0.05 / 1.60 | 63 | 16 | 207.6 | 264.69 s, 4.00 |
| 0185~inA (dim) | V1pV2 | 43.19 | 0 | 1.07 s | 0.184 / 1.543 / 4.018 | 0.08 / 2.58 | 3 | **9** | 109.4 | **202.63 s**, 4.02 |
| 0185~inA (dim) | **V3** | **44.58** | 0 | 1.00 s | 0.167 / **0.623** / 1.550 | 0.08 / 2.62 | **48** | **16** | 209.0 | 265.91 s, 3.23 |
| 0185~inB (bright) | V1pV2 | 47.65 | 0 | 1.40 s | 0.147 / 0.504 / 1.578 | 0.06 / 2.05 | 67 | 16 | 206.7 | 265.73 s, 4.01 |
| 0185~inB (bright) | **V3** | **48.12** | 0 | 1.40 s | 0.151 / 0.503 / 1.580 | 0.06 / 2.05 | 67 | 16 | 204.5 | 265.91 s, 3.75 |
| ~k10t0.1r9.8 (10x, 9.8 ms readout) | V1pV2 | 9.39 | 0 | 1.83 s | 0.140 / 0.709 / 1.535 | 0.15 / 2.79 | 13 | 16 | 209.9 | 265.55 s, 3.81 |
| ~k10t0.1r9.8 | **V3** | **9.48** | 0 | 1.83 s | 0.144 / 0.677 / 1.532 | 0.16 / 2.73 | 13 | 17 | 209.8 | 265.47 s, 4.01 |
| ~k15t0.1r9.8 | both | no takeoff: `START POSE CHECK FAILED: D -0.36 M (LIMIT +-0.30)`, the same line for both | | | | | | | | |
| ~k20t0.1r9.8 | both | no takeoff: `SPREAD 5.43 DEG (LIMIT 0.5)`, then D -1.34, the same for both | | | | | | | | |

The racing sets blur the pad frames as if the drone moved at 15-20x on the pad, so k15/k20 never pass the pad checks with either detector; their honest comparison is the frame-level one below. The racing sets are also flown at 0185's own pace by the replay (the IMU and the clock are the flight's), so their flight rows are a detector-to-fusion stress test, not a racing flight.

The 0185 and inA numbers agree with sections 10 and 11 to their last digit but the window end (255.90 s here, 255.99 there): 47.71 / 47.72, 44.58 / 44.60, inA 48 9b fixes and 16 crossings in both.

### Containment, frame level (A = V1pV2, B = V3, the same pixels, both joined to A's replay; `tools/replay/containment.py`)

| set | A published rows | violations | of them accepted by the map | what they are |
|---|---|---|---|---|
| 0185 | 10560 | 3 (missing) | **0** | f1856 (the guard fix's known consolidation, section 1), f2836-2837: bearing-only v2 rows the map called `duplicate` / `no_match` |
| inA | 10983 | 14 (5 missing, 5 class, 4 reproj) | **0** | f3224-3236 (the gate-9 pass): 9 classical `hsv+chamfer` rows at 6.8-28.5 m the map called `no_match` / `normal_tilted`, where V3 publishes the dim-ring partial or a v2 row on the blob instead; f2244 `duplicate`; f4432-4438 bearing-only `duplicate` |
| inB | 11205 | 1 (missing) | **0** | f2832, bearing-only `duplicate` |
| ~k10t0.1r9.8 | 2106 | 1 (missing) | **0** | f1856, the same consolidation |
| ~k15t0.1r9.8 | 1920 | **0** | 0 | |
| ~k20t0.1r9.8 | 963 (not joined: its replay never measured a pad pitch) | **0** | - | |

"Accepted" is read with the full pairing: the violation list of all published rows, then those whose A row the map accepted. (Pairing A's accepted rows alone pairs them with other partners on blobs both configs publish twice, and reports hundreds of false `class` violations; that is not a containment.)

### Cost (laptop, relative only)

`tools/replay/det_bench.py`: the worker's `observe_all(detect(img))` per frame, 900 in-flight frames of 0185 (file 1500-2399), budgets off, each config in a fresh process, rounds alternated. The laptop (32 cv2 threads) was shared with other jobs: the same config moved up to 9 ms between rounds, so read the ratios, not the milliseconds.

| run | orchestration | V1pV2 p50 / p90 / p99 ms | V3 p50 / p90 / p99 ms | V3 p50 against V1pV2 |
|---|---|---|---|---|
| 2 rounds | Python (the board's) | 24.67 / 37.20 / 54.51 | 31.41 / 51.20 / 65.28 | x1.27 (+6.7 ms) |
| 2 rounds | C++ frame | 22.06 / 34.14 / 50.72 | 29.94 / 48.62 / 62.87 | x1.36 (+7.9 ms) |
| 3 rounds | Python | 30.30 / 46.24 / 69.82 | 37.45 / 62.47 / 83.93 | x1.24 (+7.2 ms) |
| 3 rounds | Python, V3 with `DET_V3_SEG_CHROMA` off | 30.30 / 46.24 / 69.82 | 29.17 / 46.43 / 67.38 | x0.96 (noise) |

The chroma arm is the whole cost; the other four arms cost nothing measurable. x1.24-1.36 is above section 2's x1.15-1.18, which measured chroma + guard only and on another load. Applied to the Orin's last V1pV2 figure (~49 ms median at 25 W, PQ1 2026-09-19) it would be ~60-67 ms: **arithmetic, not a measurement**. The board bench is in the runbook (section 3 there): `det_bench.py ~/flightlogs/gollum/0185_auto --drone gollum --rounds 3 --orchestration both`.

### Not done

- Nothing has flown. No V3 run on the board, no props-off pad with V3, no Orin bench.
- The CUDA dense stage with V3: every check here ran the CPU stub (`--cuda 0`; the GPU was busy). The kernels are integer-exact against the CPU path for V1pV2 (`docs/testing/replay.md`); the chroma pass itself is CPU-only either way. On the board, run `test_detector_frame_native.py --gate-detector V3` on a span after copying 0185 there.
- k15 / k20 flight rows: no takeoff with either detector (the synthetic pad).
- `DET_V3_NF_PAD_SUPPRESS`, the union arm and `DET_V3_CREF` stay out of the preset and out of the FrameDriver, as before.
- No default changed: V1pV2 is still the default at every layer.

## 13. The rendered racing line's bad fits: four more arms

Branch `v3-racing-line-bad-fits` (from `sim-racing-line-bottlenecks` 1c2290a, 2026-10-14). The faults are the
ones `diagnostics/2026-10-14_rendered_racing_line_detectors/README.md` ("Where each fails", "The hover") found
on the rendered racing line: our own detectors on rendered pictures of the 50 deg line (Gollum's lens, rolling
shutter and sensor; the sim camera 25 deg up, `--gate-upright level`). **V1pV2 is not changed**: every arm
below is off in `flight_client/params.yaml` and on in the V3 preset only (`flight_client/detector_presets.py`).
Nothing here has flown.

**Each fault traced to code and frames, then checked on real footage** (0185 and the 61 recorded flights of
the training era, against the board-gated labels where they exist). Four are real detector defects, which the
rendered line only made easy to see; one (fault 4) belongs to V1pV2 alone.

### Fault 1: a near gate merged with the one behind it, read as the far gate (real)

**Where.** Rendered 0.85 pace, after gate 4 on both laps: f540/541 and f1086-1089 (also f675-678, f922).
The write-up's 10.3 m fit.

**Mechanism.**
1. The red mask joins gate 6 (15.1 m) and gate 10 behind it (26.9 m) into one blob.
2. The classical cascade fits ONE quad over both (`hsv+solvepnp`, 16.7-16.8 m). Its reprojection error is
   5.9-7.3 px, which passes `_MAX_REPROJ_ERR_PX` 8.0 (`gate_detector.py:1486` on the flown tree), so the fit
   is range-trusted.
3. v2 fits gate 6 alone: 15.08 m at 1.74 px, trusted. V1pV2's per-blob merge (`_merge_v2_into`,
   `gate_detector.py:6444` flown) keeps v2's copy only when no classical row on the blob is range-trusted, so v2's
   correct fit is dropped.
4. The fusion matches the 16.7 m fit to gate 10 (true 26.9 m) and accepts it at NIS 12.4-13.0.

**On real footage, the same thing.** 0185 f3165-3178: the classical fit reads 8.93-9.11 m at 7.3-7.7 px where
the labels give 9.98-10.00 m and v2 10.07 m at 1.6 px. 17 of the 26 rows are accepted by the map. Over the 61
flights there are 2227 rows where a classical corner fit past 4 px overlaps a trusted v2 fit. On the 259 of
them with a label range, the classical error is median 0.479 / p90 0.863 m against v2's 0.115 / 0.145 m, and
v2 is closer on 233 of 259.

**The arm: `DET_V3_LOOSE_FIT_YIELDS`, bar `DET_V3_LOOSE_FIT_PX` 4.0.** A range-trusted classical CORNER fit
(not the partial) whose reprojection error is past 4 px is removed where a published, range- and pose-trusted
flown v2 sighting overlaps it by more than `DET_MERGE_IOU`. v2's sighting of the blob goes out instead.
- 4.0 is v2's own trust bar (`gate_corners_v2` `trusted_reproj_px`), applied to v2's MAX residual. The classical
  number is a mean, so the bar is not generous to the classical fit.
- The code: Python `_loose_fit_yield` (`gate_detector.py:5196`, called at `:6683`); C++ `frame_v2.cpp:566`
  (the `gone[]` set, counted in `FrameResult::loose`).
- It removes only a classical row that has v2's trusted fit of the same blob, so a blob loses no range.

### Fault 2: the partial fit's vertical from the vanishing point (real; fixed only where the attitude reaches the detector)

**Where.** Rendered full pace, gate 7 on lap 2: f1102/1103, 9.73 / 9.41 m against the truth's 8.04 / 7.77 m.
The worst fits at full pace were these, then f827, f640, f444, f949, f567, f1114, f1454, f632 and f631, all
of the same kind.

**Mechanism.** These are `hsv+partial` fits (METHOD 6.6), not tight corner fits. The "reprojection 0.33 px"
the write-up read is the partial's line-fit rms, not a reprojection.
- The partial takes the gate's vertical from the members' vanishing direction, dv = L x R (`partial_geometry`,
  `gate_detector.py:5052` flown).
- Two near-parallel planes make that cross product ill-conditioned at 6-10 m, and the tilt error goes straight
  into the range.
- Re-solved with the world's down from the frame's attitude, every one of the eleven moves to the truth:
  f1102 9.73 -> 8.26 m (truth 8.04), f1103 9.41 -> 7.89 m (truth 7.77).

**On real footage.** 0185's 690 partial fits, with the attitude and the pad-measured mount tilt (+1.27 deg),
against v2 on the same gate:

| range | partial fits | vanishing point, median against v2 | attitude, median against v2 |
|---|---|---|---|
| 7-10 m | 65 | +8 % | +3 % |
| 10-30 m | 15 | +58 % | +13 % |

Inside 5 m the two agree to 0.1 %.

**The arm: `DET_V3_PARTIAL_UPRIGHT`.**
- Under `--gate-upright level`, the partial solves with the attitude's down (`partial_vertical`,
  `gate_detector.py:5105`; C++ `frame_v2.cpp:215` from `up->down_cv`).
- **Under `--gate-upright body`, which the board flies (`onboard/seqlib/args.py:616`), no attitude reaches the
  fit and the arm does nothing.** The real defect is there on 0185 too. Plumbing the attitude into the body
  mode is not done (below).

### Fault 3: the centre of a clipped gate is the mean of the corners it has left (real; the persistence is the sim camera's)

**Where.** Rendered full pace, the hover, f0-199. Gate 3, 29 m away, is cut by the picture's BOTTOM edge:
bbox 759-804 x 474-540 at the tap, `v2+corners+mixed`, bearing-only, corners oTL and oTR only.

**Mechanism.**
1. A pose-less v2 sighting's bearing is its centre, and the centre is `uv8[present].mean` (`_v2_observation`,
   `gate_detector.py:5454` flown).
2. With the two top corners that mean is the top bar's centre, half a gate high: 42.5 px from the labels'
   centre at f238.
3. The fusion matches it to gate 3 on every frame (2.9 deg off), and the estimate creeps 0.36 m/s.
4. The hover therefore never settles (the estimate is held above 0.3 m/s), and every replay in the write-up
   ran with `--hover-timeout-s 0`.

The 25 deg uptilt is what keeps one far gate on the bottom edge for the whole hover. The mean of an incomplete
corner set is a real defect on any gate the frame clips.

**On real footage.** 0185 has 97 map-accepted pose-less incomplete v2 rows. The centre against the labels'
centre (median px at 1920, rows where the label has a centre):

| set | the corners' mean (flown) | the square's similarity | affine (3+ corners), else similarity |
|---|---|---|---|
| rendered full pace | 39.2 | 23.2 | 23.2 |
| 0185, all rows | 87.3 | 25.2 | 17.0 |
| 0185, map-accepted | 68.3 | 24.8 | 13.7 |
| 0077 | 151 | 13.1 | 4.0 |
| 0044 | 106 | 11.0 | 3.9 |
| 0019 | 117 | 24.0 | 5.1 |
| 0138 | 98 | 7.6 | 8.9 |

The affine-or-similarity centre is closer than the mean on 1167 of 1178 rows.

**The arm: `DET_V3_SUBSET_CENTRE`.** A pose-less v2 sighting with an incomplete corner set (and no x-ray, no
far bearing) takes its centre from the gate's square mapped onto its present corners:
- affine when three or more are present and off one line (det > 1e-9 of the squared scale);
- otherwise the similarity of two corners;
- the outer and inner squares at their real half-widths (`inner_half_m` in the C++ publish config, which
  refuses to load without it).

The code: Python `subset_centre` (`gate_detector.py:5133`, used at `:5652`); C++ `publish_v2.cpp:77`, used at
`:216`. f238 goes from 42.5 to 26.5 px. The rest is the gate's ~60 deg turn, which two corners on one edge
cannot see.

### Fault 4: V1pV2's gate 9t fits on lap 1 (V1pV2 only, unchanged)

V1pV2's few 9t fits on lap 1 are partials at 7-8 m, 0.8-1.0 m long (f699/700 at full pace). V3 fits 9t there
with v2 (0.05 m median). V1pV2 is the flown stack and is not changed; V3 already has the answer.

### Fault 5, found on the way: a gate seen through the opening wins a member's fit (real)

**Where.** The levelled partial, on its own, made rendered full pace f593 the run's new worst fix. Gate 6 is at
4.48 m, cut by the top edge, with gate 5 seen through its opening. Off the vanishing point the fit read 7.95 m
and the map rejected it; levelled it reads 6.53 m and was accepted at NIS 11.4 (2.06 m error).

**Mechanism.**
- The opening region is bounded by red. Gate 5's outer left edge, seen through the opening, merges with the
  member and wins the R line fit.
- The opening's own bottom edge runs on past it to gate 6's real member: 41 % (f593) and 60 % (f594) of the
  span.
- The solve reads the narrowed span as range. `partial_lines`' docstring already admits that red seen through
  the opening can merge with a member.

**On real footage.** The bottom edge's overrun past the members, as a fraction of the span (most per run):

| run | most |
|---|---|
| 0185, all 690 partials | 0.031 (9.8 px) |
| 0077 | -0.002 |
| 0128 | 0.011 |
| 0134 | 0.014 |
| 0138 | -0.016 |
| 0078 | **0.255** |

- 0078 f2241-2244 run 0.11-0.25 past, and their partials read 3.3 m against the labels' 2.65-2.87 m: wrong too.
- 0122, 0139 and 0184 have no partials.
- On the rendered line: full pace f593/594 only; 0.85 pace f631-633 (0.05-0.29, 8-25 % long) and f1284-1290
  (0.04-0.32).

**The arm: `DET_V3_PARTIAL_EDGE_ENDS`, bar `DET_V3_PARTIAL_EDGE_ENDS_MAX` 0.10 (3x 0185's most).** The partial
fit is refused when a horizontal edge's inlier ends run past a member line by more than 0.10 of the members'
span.
- The code: Python `partial_edge_overrun` (`gate_detector.py:5075`), checked in `observe_partial` (`:7003`) and
  in `gate_native.NativeGateDetector.observe_partial`; C++ `frame_v2.cpp:172`.
- `fit_line_robust` returns its inliers' ends along the line (`a0`, `a1`) in Python and in C++ (`LineFit`,
  `gate_core.hpp`).
- It fires on no partial of 0185, so the bar can move only on new evidence.

### The rendered line, before and after (the write-up's scorer, `score_rendered.py`, its replay with `--hover-timeout-s 0`)

"V3 before" and "V1pV2" are the write-up's reference sightings (`reference_results/{V3,V1pV2}_rs1`); "V3 after"
is this branch's `--gate-detector V3`, the same command line (`--gate-upright level`, `DET_CAMERA_TILT_DEG` 25,
the set's readout, `DET_RS_CORRECT` on).

What moved, V3 before against V3 after:
- **The worst fix at 0.85 pace: 10.26 / 10.33 m -> 1.21 m** (fault 1); at full pace 1.57-1.69 m -> 1.21-1.49 m.
- **The PnP p95 on the clean sets: 0.46-0.61 m -> 0.26-0.29 m.** Under chroma noise 0.753 -> 0.541 m.
- **The estimate's horizontal p95 on the clean sets: 0.32-0.41 m -> 0.16-0.22 m**, and its vertical p95 about
  halves (0.20-0.28 -> 0.10-0.14 m). Under chroma noise the horizontal p95 is 0.743 -> 0.706 m and the vertical
  does not move.
- The ranged fixes a second and the recall do not drop anywhere (+0.2 to +0.7 fixes a second); the gates
  counted are unchanged.

| set | detector | recall @3 / @6 | ranged fixes/s | PnP error median / p95 / max (m) | longest without a ranged fix | estimate h median / p95 / max (m) | estimate v p95 (m) | gates counted |
|---|---|---|---|---|---|---|---|---|
| full pace, 30 fps | V1pV2 (flown) | 0.210 / 0.281 | 17.13 | 0.096 / 0.615 / 1.68 | 2.40 s | 0.138 / 0.376 / 0.74 | 0.261 | 23 |
| full pace, 30 fps | V3 before | 0.238 / 0.312 | 20.94 | 0.095 / 0.581 / 1.68 | 2.03 s | 0.116 / 0.327 / 0.54 | 0.208 | 23 |
| full pace, 30 fps | V3 after | 0.239 / 0.313 | 21.14 | 0.073 / 0.273 / 1.21 | 2.00 s | 0.079 / 0.206 / 0.34 | 0.105 | 23 |
| full pace, 60 fps | V1pV2 (flown) | 0.213 / 0.285 | 35.14 | 0.099 / 0.560 / 1.69 | 2.38 s | 0.151 / 0.387 / 0.70 | 0.345 | 23 |
| full pace, 60 fps | V3 before | 0.240 / 0.314 | 43.28 | 0.096 / 0.569 / 1.69 | 2.00 s | 0.126 / 0.319 / 0.65 | 0.278 | 23 |
| full pace, 60 fps | V3 after | 0.241 / 0.316 | 43.69 | 0.076 / 0.275 / 1.49 | 1.98 s | 0.074 / 0.217 / 0.30 | 0.119 | 23 |
| full pace, 60 fps, 4.9 ms readout | V1pV2 (flown) | 0.212 / 0.285 | 35.17 | 0.098 / 0.614 / 1.87 | 2.37 s | 0.145 / 0.406 / 0.65 | 0.348 | 23 |
| full pace, 60 fps, 4.9 ms readout | V3 before | 0.237 / 0.311 | 42.93 | 0.093 / 0.582 / 1.57 | 1.98 s | 0.120 / 0.315 / 0.68 | 0.283 | 23 |
| full pace, 60 fps, 4.9 ms readout | V3 after | 0.239 / 0.313 | 43.40 | 0.071 / 0.268 / 1.23 | 1.98 s | 0.074 / 0.214 / 0.31 | 0.134 | 23 |
| 0.85 pace, 30 fps | V1pV2 (flown) | 0.231 / 0.314 | 24.90 | 0.103 / 0.462 / 10.26 | 2.53 s | 0.111 / 0.486 / 0.78 | 0.269 | 22 |
| 0.85 pace, 30 fps | V3 before | 0.244 / 0.329 | 27.28 | 0.100 / 0.461 / 10.26 | 2.23 s | 0.107 / 0.407 / 0.69 | 0.202 | 23 |
| 0.85 pace, 30 fps | V3 after | 0.247 / 0.333 | 27.60 | 0.079 / 0.285 / 1.21 | 2.20 s | 0.070 / 0.185 / 0.24 | 0.109 | 23 |
| 0.85 pace, 60 fps | V1pV2 (flown) | 0.233 / 0.318 | 50.57 | 0.104 / 0.458 / 10.33 | 2.53 s | 0.122 / 0.517 / 0.85 | 0.359 | 22 |
| 0.85 pace, 60 fps | V3 before | 0.245 / 0.332 | 55.13 | 0.101 / 0.458 / 10.33 | 2.22 s | 0.116 / 0.391 / 0.70 | 0.261 | 23 |
| 0.85 pace, 60 fps | V3 after | 0.248 / 0.336 | 55.82 | 0.079 / 0.291 / 1.21 | 2.17 s | 0.071 / 0.160 / 0.24 | 0.136 | 23 |
| full pace, 30 fps, red clutter | V1pV2 (flown) | 0.195 / 0.271 | 16.69 | 0.098 / 0.658 / 1.68 | 2.40 s | 0.151 / 0.393 / 0.71 | 0.258 | 23 |
| full pace, 30 fps, red clutter | V3 before | 0.218 / 0.296 | 19.77 | 0.095 / 0.612 / 1.68 | 2.03 s | 0.118 / 0.330 / 0.65 | 0.230 | 23 |
| full pace, 30 fps, red clutter | V3 after | 0.220 / 0.299 | 20.12 | 0.074 / 0.260 / 1.44 | 2.00 s | 0.077 / 0.217 / 0.30 | 0.104 | 23 |
| full pace, 30 fps, chroma noise | V1pV2 (flown) | 0.100 / 0.196 | 15.84 | 0.107 / 0.729 / 1.84 | 2.43 s | 0.138 / 0.773 / 1.32 | 0.360 | 22 |
| full pace, 30 fps, chroma noise | V3 before | 0.108 / 0.211 | 17.31 | 0.109 / 0.753 / 1.84 | 2.43 s | 0.146 / 0.743 / 1.20 | 0.376 | 22 |
| full pace, 30 fps, chroma noise | V3 after | 0.110 / 0.214 | 17.89 | 0.102 / 0.541 / 1.72 | 2.40 s | 0.114 / 0.706 / 1.25 | 0.373 | 22 |

The worst fixes that are left are of three kinds:
- v2 trusted fits 0.6-1.7 m short: gate 9t at 9.5 m (f692), and gates 2, 4, 5 and 6 at 15-19 m;
- at 0.85 pace, one partial at gate 8 (f1291: 3.81 m against 2.67);
- on red clutter, one classical fit on gate 6 at 6.1 px with no v2 fit on the blob (f828, 1.44 m).

None of these was traced.

**The hover without the replay-only timeout** (`--hover-timeout-s` at its default of 5; the estimate's
horizontal speed over the hover's first 4 s; it settles at 0.3 m/s held for 0.5 s after `hover_s` 4):

| set | detector | COURSE starts | estimate's horizontal speed, median / p95 / max (m/s) | under 0.3 m/s |
|---|---|---|---|---|
| full pace 30 fps | V1pV2 | 9.00 s (timed out) | 0.288 / 0.400 / 0.480 | 52 % |
| full pace 30 fps | V3 before | 9.00 s (timed out) | 0.288 / 0.400 / 0.463 | 52 % |
| full pace 30 fps | **V3 after** | **4.00 s (settled)** | 0.096 / 0.152 / 0.164 | 100 % |
| 0.85 pace 30 fps | V1pV2 | 9.00 s (timed out) | 0.306 / 0.398 / 0.430 | 48 % |
| 0.85 pace 30 fps | V3 before | 9.00 s (timed out) | 0.306 / 0.398 / 0.430 | 48 % |
| 0.85 pace 30 fps | **V3 after** | **4.00 s (settled)** | 0.112 / 0.197 / 0.220 | 100 % |

With V3 after, the replay enters COURSE when the recorded flight left (4 s), so its scores are the same with
and without `--hover-timeout-s 0`.

### 0185 (the flown run, held out): containment, the replay, the identity check

**Containment** (`tools/replay/containment.py`; A = V1pV2, B = V3; the same pixels, both joined to A's replay;
`v1pv2_frames --replay-dir` with the frames-fed list). V3 before and V3 after give the same result, row for row:

| B | A's published rows | violations | of them accepted by the map | what they are |
|---|---|---|---|---|
| V3 before | 11851 on 4817 frames | 3 (missing) | **0** | f1856, f2836, f2837 (section 12's three) |
| V3 after | 11851 on 4817 frames | 3 (missing) | **0** | the same three. A's map status on them: `normal_tilted`, `duplicate`, `no_match` |

(Section 12 counted 10560 A rows. That figure was taken without the frames-fed join, so the frames counted
differ; the three violations are the same.)

**What the four arms change on 0185** (published rows, V3 before against V3 after, by frame): 343 of 4819 frames.
- **317 frames: the clipped-gate centre** moves a pose-less `v2+corners+mixed` bearing.
- **26 frames: the loose yield.** A classical `hsv+solvepnp` fit at 4.2-7.7 px (4.2-17.2 m) gives way to v2's trusted fit on
  f1980, f3165-3178, f3437-3452, f3620, f4770 and f4822. On the 4 of those rows with a label range the
  classical error is 1.03 m and v2's 0.11 m; the map had accepted 17 of the 26 classical rows.
- The levelled partial and the edge ends change nothing: 0185 replays under body, and its most overrun is 0.031.

**The replay** (`tools/replay/run.py one replay gollum_0185 --extra-args "--gate-detector V3"`; the
scoreboard, `tools/learned/eval/scoreboard.py --from-run`, window [takeoff, 255.99 s]; NIS over the armed span;
9b = accepted fixes on gate 9b with t_cap in 196-199 s):

| config | fixes/s | accepted in the window | max gap | cross-track p50 / p95 / max (m) | NIS p50 / p95 | 9b | crossings | s max | LAND, \|xt\| |
|---|---|---|---|---|---|---|---|---|---|
| V1pV2 | 47.34 | 7054 | 1.42 s | 0.142 / 0.483 / 1.540 | 0.047 / 1.526 | 63 | 16 | 206.2 | 265.29 s, 4.01 |
| V3 before | 47.72 | 7111 | 1.42 s | 0.143 / 0.485 / 1.540 | 0.049 / 1.515 | 63 | 16 | 207.6 | 264.69 s, 4.00 |
| **V3 after** | **47.85** | 7129 | 1.42 s | 0.140 / 0.477 / 1.550 | 0.048 / **1.336** | 65 | 16 | 207.9 | 264.77 s, 4.00 |

`run.py check gollum_0185`: **SAME** on this branch.

### The indoor sets (V3 before = this branch's parent, the same adapter, scoreboard and recall)

These are the sets V3 is judged on. Each is run through the sightings pipeline as section 12 runs it:
`v1pv2_frames --mode schedule`, with the replay's own frames-fed list (every 10th frame on k10), then
`run.py --sightings`, then the scoreboard over [takeoff, V1pV2's last fix]. The corner recall is against the
board-gated labels (k10 against its own). V3 before is this branch's parent tree, run through the same
pipeline.

| set | V3 | fixes/s [takeoff, last fix] | lost > 3 s | max gap | cross-track p50 / p95 / max (m) | crossings | final s | LAND, \|xt\| | corner recall @3 / @6 | gate instances found | published (classical / v2 / partial) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0185 original | V3 before | 47.72 | 0.0 s | 1.42 s | 0.143 / 0.485 / 1.540 | 16 | 207.6 | 264.69 s, 4.00 | 0.4862 / 0.5436 | 0.7383 | 7165 / 2970 / 690 |
| 0185 original | **V3 after** | 47.85 | 0.0 s | 1.42 s | 0.140 / 0.477 / 1.550 | 16 | 207.9 | 264.77 s, 4.00 | 0.4877 / 0.5450 | 0.7385 | 7139 / 3016 / 690 |
| 0185~inA (dim) | V3 before | 44.60 | 0.0 s | 1.00 s | 0.167 / 0.623 / 1.550 | 16 | 209.0 | 265.91 s, 3.23 | 0.3228 / 0.3893 | 0.7036 | 7033 / 4098 / 671 |
| 0185~inA (dim) | **V3 after** | 45.27 | 0.0 s | 1.00 s | 0.170 / 0.697 / 1.508 | 16 | 209.6 | 265.91 s, 3.42 | 0.3332 / 0.3982 | 0.7040 | 6862 / 4359 / 671 |
| 0185~inB (bright) | V3 before | 48.12 | 0.0 s | 1.42 s | 0.151 / 0.502 / 1.580 | 16 | 204.5 | 265.91 s, 3.75 | 0.4582 / 0.5255 | 0.7349 | 7398 / 3426 / 660 |
| 0185~inB (bright) | **V3 after** | 48.26 | 0.0 s | 1.42 s | 0.150 / 0.494 / 1.580 | 16 | 204.3 | 265.91 s, 3.65 | 0.4621 / 0.5287 | 0.7350 | 7351 / 3498 / 660 |
| ~k4t5 (4x, 5 ms exposure) | V3 before | 47.18 | 0.0 s | 1.42 s | 0.140 / 0.453 / 1.534 | 16 | 209.0 | 265.23 s, 4.01 | 0.4670 / 0.5405 | 0.7313 | 6925 / 2947 / 685 |
| ~k4t5 (4x, 5 ms exposure) | **V3 after** | 47.42 | 0.0 s | 1.42 s | 0.140 / 0.497 / 1.541 | 16 | 208.6 | 265.05 s, 4.00 | 0.4682 / 0.5420 | 0.7314 | 6895 / 2994 / 685 |
| ~k10t0.1r9.8 (10x, 9.8 ms readout), every 10th frame | V3 before | 4.63 | 0.0 s | 2.34 s | 0.165 / 0.630 / 1.555 | 16 | 209.0 | 264.95 s, 3.96 | 0.4472 / 0.5038 | 0.6849 | 852 / 293 / 68 |
| ~k10t0.1r9.8 (10x, 9.8 ms readout), every 10th frame | **V3 after** | 4.63 | 0.0 s | 2.34 s | 0.166 / 0.637 / 1.560 | 16 | 208.8 | 264.99 s, 3.84 | 0.4472 / 0.5041 | 0.6849 | 849 / 299 / 67 |

**Nothing is lost.** On every set:
- fixes a second are equal or up (+0.13 to +0.67);
- the crossings are 16 = 16;
- the corner recall is equal or up.

The cross-track p95 rises on inA (+0.07 m) and k4t5 (+0.04 m) and falls on the original and on inB. It is the
estimate against the path, not against a truth, so its sign cannot be read as better or worse.

**What changed:**
- **inA:** 1161 of 4475 frames differ, most of them a clipped-gate bearing moved. On 171 frames a loose
  classical fit gives way to v2's.
- **k10:** 39 of 497 frames differ.
  - Most of them are bearings.
  - On 4 frames a loose classical fit yields.
  - On f2991 the edge-ends check refuses a 2.32 m partial. The next frames read 2.71 / 2.54 m, and the
    original file has no partial on f2991. That partial was not fed to the map.

### Parity and the tests

**C++ against the Python reference** (`flight_client/test_detector_frame_native.py`, the C++ frame against the
Python orchestration, every field bit for bit): ALL SAME on these 0185 spans (start+frames):
- V3: 900+300 and 4416+20; 3160+25 (the loose yield); 985+40 and 1165+25 (the clipped-gate centre);
- V3 under `--gate-upright level`: 1560+45 at an attitude of 3 / -8 deg, and 900+200 at 15 / -30;
- V1pV2: 900+300 in body and 900+200 in level;
- the edge-ends check stressed at a bar of -0.02, so that it fires: 1200+400 (on 40 of 48 partials) and
  2750+300 (on 152 of 215).

**The ROS `FrameDriver` against the replay path under the V3 preset's parameters**
(`flight_client/test_frame_driver_native.py`): ALL SAME on 0185 3150+120 (364 sightings) and on inA 3211+48
(168 sightings, 35 of them partial, the dim arm's count unchanged).

**`tools/sim_racing/test_v3_bad_fits.py`, 16 tests.** Units for each arm's function, then each fault's frame
through `v1pv2_frames --frame-range` with the arm on and off:
- loose yield: rendered 0.85 f540/541 and 0185 f3170;
- levelled partial: f1102/1103, on within 0.35 m of the truth, off more than 1.2 m long;
- edge ends: f593/594, off a partial more than 1.9 m long, on none;
- clipped-gate centre: hover f238-241, off more than 35 px, on under 30 px.

**Each test fails with its arm broken, checked:**
- the four C++ branches disabled (`if (false && ...)`) and the module rebuilt: the 5 frame tests fail, the 11
  units pass;
- the four Python functions replaced by the flown behaviour: the 10 unit tests that use them fail.

`onboard/test_detector_presets.py`, `test_partial_dim.py` and `test_gate_native.py` pass (5).

### Not done

- **Nothing has flown.** No V3 run on the board, no Orin bench, and the CUDA dense stage was not checked
  (`--cuda 0` everywhere).
- **The levelled partial is a no-op on the board** (`--gate-upright body`). The defect is real on 0185 (+8 % at
  7-10 m, +58 % past 10 m against v2), but the fix needs the frame's attitude passed into the body mode's
  partial fit. That is not done.
- **The clipped-gate centre's residual** (23-26 px with two corners on one edge) is the gate's turn. Only a pose
  can remove it.
- **The worst fits that are left** (above) were not traced.
- **The fix-noise model is untouched.** These arms change which fits are published, not how the fusion weighs
  them.
- **Fault 4 is V1pV2's**, and V1pV2 does not change.
- **Cost.** The four arms add a few arithmetic operations per published sighting and one comparison per partial
  fit. Their latency is not measured side by side.
- **No default changed.** V1pV2 is the default at every layer. **The owner decides defaults.**

## 14. The ill-conditioned partial range goes out bearing-only (`DET_V3_PARTIAL_RANGE_CONDITIONING`)

**What it is.** The partial fit (a gate with one or two sides out of frame) takes the gate's vertical from its own
left and right edges, which are nearly parallel, so a sub-degree line error is a 1-8 degree vertical error and 5-18 %
of range per degree at 5-6 m. On 0185 that is the long read on the stacked gate 9b (x1.09 at 4.5-6 m, x1.17 at 6-8 m,
up to x1.69, section 13); in the simulator the sign is the opposite. The arm does not guess which fits are wrong: it
carries each fitted line's own uncertainty through the same solve that produced the range, and when the resulting
range sigma is past a bar the sighting is **published bearing-only** through the path every other demotion uses
(`range_trusted` and `reliable` cleared, the gate normal dropped, `localize_reason` says why; the bearing, the centre
and the range number stay on the observation). The fusion, the ESKF and `Noise()` are untouched.

- Off in `flight_client/params.yaml`; on, with its two numbers pinned, only in `PRESETS["V3"]`:
  `DET_V3_PARTIAL_RANGE_CONDITIONING`, `DET_V3_PARTIAL_RANGE_LINE_END_PX` 1.0, `DET_V3_PARTIAL_RANGE_SIGMA_MAX` 0.05.
- Python reference, `gate_detector.py`: `partial_range_sigma(lines, upright, end_px, frame_scale)` is a **pure function**
  of the fitted lines (their `p0`, `v`, `len`), the attitude's vertical (or None) and the two numbers. It returns
  `(r0, sigma)` and touches no observation, map or state, so a consumer that wants a fix's covariance (the pose
  uncertainty work in the fusion) can call it on any partial fit. `partial_condition_demote(o, lines, upright)` applies
  it. C++: `FrameV1pV2::partial` in `native/detector_v2/frame_v2.cpp`, the same arithmetic in the same order.
- **The sigma is logged on every partial sighting while the arm is on**, kept or demoted:
  `GateObservation.partial_range_sigma_m` (None when the arm is off or the sighting is not a partial; inf when a
  draw had no solution), and a column of the replay's sightings parquet (`tools/replay/v1pv2_frames.py`). It is not
  in the board's flight log or the ROS sighting message; that is not done.

**The line model and the propagation.** Each fitted line is uncertain by `e` = LINE_END_PX (1 sigma at each of its
two ends, px at the calibration's native width, scaled by `FRAME_SCALE` to the working width): the orientation by
`sqrt(2) e / length` about the line's centroid, the offset by `e / sqrt(2)` along its normal; eight independent errors
for L, R, T, B. Sixteen sigma-point solves (the rows of a 16 x 16 Walsh-Hadamard matrix: every draw moves all eight
errors by +-sigma, and any two errors are orthogonal over the draws) go through `partial_vertical`, `partial_solve`
and the camera-to-body shift; sigma is the rms of the draw ranges about the nominal range. A draw with no solution
makes sigma infinite (the fit is on a cliff), and infinite is demoted. A first version perturbed one error at a time
and added the shares; it was erratic, because the solve has cliffs and a single-axis step lands on one side of them.
Hand-worked check (a test): a gate square to the camera, long members, a top edge for the height: sigma / range =
e / (the opening's width in px).

**The bar, and how it was chosen.** `e`: the labelled 9b edges (`f2_real`, 80 fits) put the line-end error at
0.47-0.58 px at the 960 tap, about 1.0 px native; 1.0 is also the value that ranks best (AUC of sigma against
"range off the estimate-to-map-gate range by more than 8 / 12 / 20 %" = 0.82 / 0.89 / 0.975; 0.5, 1.5 and 2.0 px are all
lower). The bar is a knee, measured on all 690 published partial fits of the original 0185 (the reference is the
estimate's range to the map gate, a bound on the gate and not a label):

| bar | demoted of 690 | of the 119 off by > 10 % | of the 86 the fusion rejected | of the 604 it accepted | of the 415 accepted and within 5 % |
|---|---|---|---|---|---|
| 3 % | 189 | | | | |
| 4 % | 145 | 74 | 56 | 89 | 26 |
| **5 %** | **128** | **67** | **49** | **79** | **19** |

Below 5 % each step costs good fits faster than it catches wrong ones. This is a calibration on one run, and the
same run is the held-out check below, so those two are not independent; the sim flights are.

**What it does on 0185.** The original, V3 with the arm off against on (the arm is the only difference),
`tools/replay/containment.py`: 128 `class` violations, all of them partial sightings, none missing, no frame
absent: **the arm demotes 128 of 690 partials**. 79 of those had been accepted by the fusion. By design a
demotion of an accepted row is a containment violation: the row is still published, as a bearing. In 9b's
3.5-9 m (80 partial fits) 25 are demoted (7 the fusion had accepted, 18 it had rejected); no accepted fit that is
wrong by more than 10 % is left, 18 rejected ones are. On the 80 labelled 9b fits: 3-4.5 m none demoted, 4.5-6 m 13 of
28, 6-8 m 10 of 18; the kept fits at 4.5-8 m are still x1.16-1.19 long, so **the arm removes about half of the long
reads, and the systematic bias under the rest is not line noise** (even the labelled lines give +9-16 % there).
A frame like f2868 (x1.66 against the label, three lines, sigma only 3.2 %) is not caught.

Replay scoreboard (window rule, `tools/learned/eval/scoreboard.py`; "V3 off" is V3 with the arm off):

| set | | fixes/s | crossings | NIS p95 | 9b fixes 196-199 s | cross-track p50 (m) |
|---|---|---|---|---|---|---|
| 0185 | V1pV2 | 47.34 | 16 | 1.526 | 63 | 0.142 |
| 0185 | V3, arm off | 47.85 | 16 | 1.336 | 65 | 0.140 |
| 0185 | V3, arm on | 48.25 | 16 | 1.088 | 65 | 0.141 |
| ~inA | V3 off / on | 45.27 / 45.43 | 16 / 16 | 2.503 / 2.193 | 48 / 49 | 0.170 / 0.169 |
| ~inB | V3 off / on | 48.26 / 48.31 | 16 / 16 | 1.868 / 1.752 | 68 / 68 | 0.150 / 0.150 |
| ~k4t5 | V3 off / on | 47.42 / 47.65 | 16 / 16 | 1.276 / 0.977 | 60 / 60 | 0.140 / 0.141 |

On every set the arm lowers NIS p95, loses no crossing and no fix rate, and the arm-off run's containment in the
arm-on run shows only `class` violations (partials turned to bearings: 128, 147, 81, 121 on 0185, ~inA, ~inB,
~k4t5), none missing, no absent frame. `python3 tools/replay/run.py check gollum_0185` (V1pV2, the arm untouched):
SAME.

**In the simulator** (rung 4, PQ1 settings, `disturbance:=pq1_0185_fit`, seeds 1 2 3 6 7, `fly_rung4.sh`; "passed
9" = arc length past 116 m without striking gate 9):

| detector | passed gate 9 | where the others ended |
|---|---|---|
| V1pV2 (this tree) | 3 of 5 (seeds 1, 3, 6) | 9b left post (s 113.3), 9t right post (s 108.0) |
| V3, arm off | 0 of 5 | s 108.1-113.7, 9t / 9b posts at 0.5-2.4 m/s |
| V3, arm on | 0 of 5 | s 108.2-113.7, 9t / 9b posts at 0.5-2.2 m/s |

The earlier 1 of 5 for V1pV2 is not reproduced in this tree (3 of 5); the run is not bit-repeatable, so five seeds
are a count and not a rate. **The arm does not rescue gate 9 in the sim, and V3 without it does not either.** What it
does change is the estimate on the approach: from s = 98 m to the strike the estimate's median error against the
simulator's truth is 0.05 m with the arm (seeds 2, 3, 6, 7; 0.30 m on seed 1) against 0.22-0.33 m with it off, and
V1pV2's 0.12-0.42 m. The strike then comes in the last 1.2 m: on seed 2 the estimate is within 0.04 m of truth until
2 s before the strike, then goes +0.34 / +0.44 / +0.55 m east of truth (and 0.4-0.64 m south) over the last second,
toward the gate's centre, while the drone is 0.55 m west of the centre and hits the 9t post at 0.5 m/s. The accepted
fixes there are all 9t partials at 1.5-3.0 m, which the arm does not touch (a fit that near has a small sigma).
**So the sim's gate-9 failure under V3 looks like near-field (1.5-3 m) partial fits pulling the estimate 0.3-0.6 m,
not the long-range conditioning this arm treats.** Not traced further. Of the gate-9 partial sightings from s = 98 m
in the arm-on runs, 46-87 of 77-139 went out as bearings.

**Parity and the tests.** `tools/sim_racing/test_v3_partial_range_conditioning.py`: the hand-worked sigma, a scene
kept and a scene demoted (27 %), a fourth line halving sigma, an unsolvable draw giving infinity, the defaults (off in
`params.yaml`, on only in V3), and 0185's file frames 2870-2989 through the whole frame stage with the arm on and off.
`flight_client/test_detector_frame_native.py` compares **every field of every observation, bit for bit, Python
against C++**, `partial_range_sigma_m` included; ALL SAME on V3 900+300, 4416+20, 3160+25, 2750+300 (215 partials, 77
demoted), 2870+120; the stress runs SIGMA_MAX 0.01 on 1200+200 and SIGMA_MAX 0.02 with LINE_END_PX 2.0 on 2850+200
(180 partials, 149 demoted); `--upright-rp 15,-30` and `3,-8` (the levelled vertical); V1pV2 900+300 (untouched).
Broken on purpose, each fails: sigma forced to 0 (3 of the 5 unit tests), sigma doubled (the hand-worked one), the
preset's arm turned off (the defaults test), the C++ sigma halved (parity at f2870: 0.2133 against 0.1067), the C++ bar
ignored (parity at f2871: 3 against 1 observations).

### Not done

- **Nothing has flown.** No board run, and no Orin timing of the sixteen extra solves.
- **The per-sighting sigma is in the replay parquet, not in the board's log or the ROS message.**
- **The bias is not conditioning.** Kept fits at 4.5-8 m on 0185 stay x1.16-1.19; a rigid model of the stacked gate
  (separate work) is what addresses it.
- **The calibration is one run.** The line error and the bar were fit on 0185's 690 partials and the 80 labelled 9b
  fits; they are checked on three variants of the same run and in the sim, not on a second flight.
- **The sim's 9t near-field failure** (above) is untreated.
- **The 0185 frame test's own break-on-purpose** was done through the C++ parity test, not by breaking the frame test.
- **No default changed.** The arm is off everywhere except `--gate-detector V3`. **The owner decides defaults.**

## 5. What is NOT done

- **Latency is laptop-only; the Orin bench decides.**
  - The candidate (chroma + guard): +4.6 / +7.3 / +7.5 ms by load against the +5 bar, x 1.15-1.18 (section 2).
  - The candidate + union arm: x1.53 over V1pV2 on 0185 (+18.9 ms at a 35.6 ms OFF median); the union arm alone x1.26-1.46 (section 7).
  - The owner's three options for the chroma arm are unchanged (section 2). The laptop ratio of x 1.18 applied to the Orin's V1pV2 at 28.7 / 36.8 / 44.8 ms is arithmetic, not a measurement.
- **The full-span outdoor sets are gone.** The `_t300_labels` rows are on 300 non-consecutive frames, so their localize persistence is not the flight's.
- **`~k3t2`, `~k4t1` and `~k4t0.5` were not measured**, so the exposure-time axis at k4 is unread.
- Nothing here has flown. Containment and the scoreboard come from the one held-out run, 0185.
- **No default changed.**
  - In `flight_client/params.yaml`, `DET_V3_SEG_CHROMA`, `DET_V3_FILTER_COLOUR_GUARD_FIX`, `DET_V3_NF_PAD_SUPPRESS`, `DET_V3_CREF_*` and the four racing-line arms (section 13) are `false`, and `DET_V3_UNION_ARMS` is empty.
  - The candidate is a named preset, `--gate-detector V3` (`flight_client/detector_presets.py`; section 12).
- **`DET_V3_CREF`'s publish rule is not configured in the ROS node's `FrameDriver`.** Its `publish` config loads `cref_tilt_sin` only when present. The refinement itself is in the pipeline the FrameDriver runs.
- **The union arm's final dedup is not in the ROS node's C++ `FrameDriver`.** The FrameDriver calls `detect_gates_v2` (frame_driver.cpp:102), so it runs `union_stage` and the C++ publish rule. But `gate_detector.union_dedup` (IoU > 0.3 or centre inside, against every V1pV2 row) is Python; port it before that node flies the arm.
- **No working frame gate for the union arm** (section 7).
- **The ROS node's flight path (`FrameDriver`) and the candidate.** It carries everything the candidate turns on: the chroma arm and the guard fix (in the v2 pipeline and publish it runs), `DET_MERGE_IOU` / `DET_V2_FILTER_MIN_CONFIRMED` (configuration), `DET_V3_CHROMA_SAME_BLOB_IOU` (the publish config and, since the port, the frame config) and `DET_V3_PARTIAL_DIM` (`FrameV1pV2::frame`; the driver's sighting now takes a dim fit's area from the fit, where it read `dets[ring]` at ring -1 before). Before the port the driver's frame config was a hand copy without the same-blob constant or the arm, so the node would have flown neither. Proof, `test_frame_driver_native.py` (driver against the replay path, every field bit for bit): with the candidate's parameters, ALL SAME on 0185~inA camera 3211-3258 (168 sightings, 35 of them the arm's partials; V1pV2 there: 128 sightings, no partial) and on 0185 original file frames 3150-3269 and 900-1199; V1pV2 on 900-1199 too; the inA case fails with the arm dropped from the driver's config (checked). `run.py check gollum_0185` SAME. **What the flight path lacks:** `DET_V3_NF_PAD_SUPPRESS`, the union arm's final dedup and `DET_V3_CREF`'s publish rule, all off in the candidate (below). The partial-dim arm's latency is not measured side by side (section 11).
- **`DET_V3_T_LOC_SIZE_AGREE_FRAC` 0.3's 0185 regression is unexplained** (section 6); no further work.
- **Labels:** the final table is on the board-gated labels (section 6). The Python `tools/learned` suite on learned-detector has one unrelated failing test from the labels agent's exposure commit, which they are fixing.
- **`DET_V3_NF_PAD_SUPPRESS` is not in the ROS node's C++ `FrameDriver`.** It must be ported before that node flies it (section 4b).

## 6. The label sweep (track C A2): the baseline A0 and the rules

The scorer is `tools/replay/v3_labels.py`: `score` scores a run, `oat` runs the one-at-a-time sweep, and `table` prints the stage-1 table.

### Stage 1 results (PROVISIONAL: one more label rewrite is coming)

**Status.** Both bases are complete, 96 configs each: arm off (`sweep/oat`) and `DET_V3_NF_PAD_SUPPRESS=1` fixed (`sweep/oat_nf`).

**Re-scored on one label set** (`sweep/rescore.py`: oat's own `diff`, `containment` and monitors, labels read once, sha256 stored on every row; `oat_rescored.jsonl`, `oat_nf_rescored.jsonl`).

- Why: labels_0108 / 0124 / 0127 / 0129 were rewritten on 2026-10-10 between 17:57 and 18:17, while the sweep ran. oat reads the labels once per process.
- Effect of the re-score: the arm-off rows moved by at most 5e-6 in dJr; the nf rows not at all (that process started after the rewrite). No admissibility flips and no lower-CI sign flips.
- A0 on these labels: J -61.6781 (was -61.6675).
- Label sha256 (first 12): 0044 219f07bcc3be, 0127 969ff2b1444d, 0133 3ed3c67bab3f, 0129 f77ef7834a22, 0128 a8b2d384e029, 0121 e8b3367de22f, frodo_0167 3966daf45c1b, 0108 fc36eae88bc3, 0124 520279603a83.

**The final table waits for the labels agent's per-track re-gating** (tracks the board never associated become hard negatives) and the measured exposures. The candidate's nine-flight dJr and the 0185 gate will be re-stated on those labels.

Arm-off base, the top 14 by the dJr lower CI (`v3_labels.py table`):

| # | key: default -> value | dJr [95 % CI] | dJ [95 % CI] | binding_tp | binding (all rows) | labelled, no label | unlabelled frame | strict | worse > 0.1 px | admissible | FP / far / nf per frame | det_ms p50 / p99 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | DET_V3_T_SEG_HYST_MIN_R: 80 -> 96 | +0.0104 [+0.0038, +0.0184] | -0.0065 [-0.0965, +0.0764] | 395 | 579 | 182 | 2 | 1809 | 530 | no: 9 flights | 0.6303 / 0.8314 / 0.3972 | 34.4 / 112.7 |
| 2 | DET_V3_T_REF_HALF_W_PX: 8.0 -> 6.4 | +0.0056 [+0.0037, +0.0075] | +0.0056 [+0.0037, +0.0075] | 264 | 378 | 114 | 0 | 1384 | 694 | no: 9 flights | 0.6301 / 0.7823 / 0.3972 | 49.6 / 250.4 |
| 3 | DET_MERGE_IOU: 0.5 -> 0.6 | +0.0025 [+0.0014, +0.0036] | +0.0025 [+0.0014, +0.0036] | 0 | 1 | 1 | 0 | 1 | 0 | yes | 0.6301 / 0.7907 / 0.3972 | 30.6 / 64.3 |
| 4 | DET_V3_T_REF_MIN_PTS: 8 -> 6 | +0.0022 [+0.0011, +0.0035] | +0.0022 [+0.0011, +0.0035] | 106 | 179 | 73 | 0 | 365 | 256 | no: 8 flights | 0.6301 / 0.7833 / 0.3972 | 39.8 / 125.2 |
| 5 | DET_V3_T_REF_MIN_CONTRAST: 25.0 -> 20.0 | +0.0020 [+0.0010, +0.0031] | -0.0149 [-0.0514, +0.0028] | 152 | 233 | 81 | 0 | 1580 | 451 | no: 8 flights | 0.6303 / 0.7835 / 0.3972 | 39.6 / 132.1 |
| 6 | DET_V2_MAX_BEARING: 2 -> 3 | +0.0016 [+0.0007, +0.0028] | -0.0321 [-0.0840, +0.0021] | 0 | 0 | 0 | 0 | 0 | 0 | yes | 0.6304 / 0.7888 / 0.3972 | 29.1 / 62.4 |
| 7 | DET_V3_T_LOC_SIZE_AGREE_FRAC: 0.25 -> 0.3 | +0.0015 [+0.0004, +0.0028] | +0.0015 [+0.0004, +0.0028] | 0 | 0 | 0 | 0 | 0 | 0 | yes | 0.6301 / 0.7830 / 0.3972 | 42.0 / 88.0 |
| 8 | DET_V3_T_REF_SAMPLES: 32 -> 38 | +0.0012 [+0.0003, +0.0021] | +0.0180 [+0.0005, +0.0536] | 108 | 169 | 60 | 1 | 2292 | 417 | no: 9 flights | 0.6299 / 0.7846 / 0.3972 | 47.7 / 143.9 |
| 9 | DET_V2_FILTER_MIN_HITS: 2 -> 1 | +0.0006 [+0.0002, +0.0011] | -0.0163 [-0.0520, +0.0009] | 1 | 2 | 1 | 0 | 2 | 0 | no: 1 flights | 0.6303 / 0.7830 / 0.3972 | 33.2 / 72.7 |
| 10 | DET_V2_FILTER_MIN_CONFIRMED: 4 -> 3 | +0.0006 [+0.0002, +0.0011] | +0.0006 [+0.0002, +0.0011] | 0 | 0 | 0 | 0 | 0 | 0 | yes | 0.6301 / 0.7831 / 0.3972 | 34.6 / 77.2 |
| 11 | DET_V3_T_SEG_OPENING_MIN_FRAC: 0.05 -> 0.06 | +0.0006 [+0.0001, +0.0011] | +0.0006 [+0.0001, +0.0011] | 25 | 56 | 31 | 0 | 56 | 2 | no: 6 flights | 0.6301 / 0.7836 / 0.3972 | 78.4 / 221.4 |
| 12 | DET_MERGEGUARD_ASPECT: 1.35 -> 1.62 | +0.0001 [+0.0000, +0.0004] | +0.0001 [+0.0000, +0.0004] | 25 | 25 | 0 | 0 | 25 | 0 | no: 2 flights | 0.6301 / 0.7830 / 0.3972 | 32.5 / 68.8 |
| 13 | DET_V2_FILTER_REPROJ_ALPHA: 0.025 -> 0.03 | +0.0001 [+0.0000, +0.0003] | +0.0001 [+0.0000, +0.0003] | 0 | 0 | 0 | 0 | 0 | 0 | yes | 0.6301 / 0.7830 / 0.3972 | 53.9 / 128.6 |
| 14 | DET_V2_FILTER_REPROJ_K: 2.0 -> 2.4 | +0.0001 [+0.0000, +0.0003] | +0.0001 [+0.0000, +0.0003] | 0 | 0 | 0 | 0 | 0 | 0 | yes | 0.6301 / 0.7830 / 0.3972 | 53.2 / 144.0 |

**The nf-pad base gives the same dJr and CIs (to 4 decimals) and the same admissibility on every config; the order differs only among ties at +0.0001.** Its base J (-23.0180) and FP / nf per frame (0.2435 / 0.1749) differ, because the arm removes near-field rows.

On each base, 33 of 96 configs are admissible (binding_tp 0 on all nine flights, far / nf within 1.1 x base).

Stage-2 candidates (admissible, dJr lower bound > 0), identical on both bases:

- `DET_MERGE_IOU` 0.5 -> 0.6: +0.0025 [+0.0014, +0.0036]
- `DET_V2_MAX_BEARING` 2 -> 3: +0.0016 [+0.0007, +0.0028]
- `DET_V3_T_LOC_SIZE_AGREE_FRAC` 0.25 -> 0.3: +0.0015 [+0.0004, +0.0028]
- `DET_V2_FILTER_MIN_CONFIRMED` 4 -> 3: +0.0006 [+0.0002, +0.0011]

Lower bound > 0 but NOT admissible: `HYST_MIN_R` 96 (binding_tp 395, carried as the union arm, section 7), `REF_HALF_W_PX` 6.4 (264), `REF_MIN_PTS` 6 (106), `REF_MIN_CONTRAST` 20 (152), `REF_SAMPLES` 38 (108), `FILTER_MIN_HITS` 1 (1), `OPENING_MIN_FRAC` 0.06 (25).

**Final re-score on the board-gated labels (2026-10-11).** The labels agent re-gated positives per track by the board's own `mapgate.csv` (D-128 amended; `tools/learned/data/labels_board/`). Six of the nine sessions are gated; 0044, 0108 and 0129 are not and keep their files. Instances whose track the board never associated leave the ground truth as `board_no_match` / `board_fragment` / `board_unreviewed` / `board_frame_held`, which the scorer already treats as not accepted. (The gated files store a missing corner as null, not NaN; `v3_labels.load_labels` now reads both, `6114a86`, and the old sets score as before.)

| session | sha256 (first 12), gated | changed |
|---|---|---|
| 0044 | 219f07bcc3be | no (not gated) |
| 0108 | fc36eae88bc3 | no (not gated) |
| 0121 | 006b4a4cd88c | gated, no instance excluded |
| 0124 | 1bffc90b322e | gated, no instance excluded |
| 0127 | 103416524c58 | gated, no instance excluded |
| 0128 | 27194cdabe01 | 1 instance `board_unreviewed` |
| 0129 | f77ef7834a22 | no (not gated) |
| 0133 | 6f20f9aa89f3 | 5 frame-held, 1 unreviewed |
| frodo_0167 | b084010e0dba | 84 frame-held, 23 fragment |

- **Stage 1, both bases, all 96 configs:** A0 J -61.6781 -> -61.7636 (nf-pad base -23.0180 -> -23.0512); dJr moves by at most 0.0003; **admissibility unchanged (33 of 96 on each base) and the stage-2 picks are the same four**. One lower-bound sign flip: `DET_V3_T_MASK_RED_DOM_MIN_R` 54 (+0.0016 [-0.0001, +0.0034] -> +0.0019 [+0.0003, +0.0036]), not admissible either way (binding_tp 240 -> 225). Outputs `gsc/oat_relabel.jsonl`, `gsc/oat_nf_relabel.jsonl`.
- **The candidate on the gated labels** is in section 10; every row moves by at most 0.0003.

**Stage 2, the result of record: `DET_MERGE_IOU` 0.6 + `DET_V2_FILTER_MIN_CONFIRMED` 3.**

The four together (`stage2/`) gave dJr +0.0061 [+0.0043, +0.0082] but dJ -0.0276 [-0.0797, +0.0072] and FP/frame +0.0003, all from one key. Bar: FP per frame <= V1pV2. Two keys came out:

- **`DET_V2_MAX_BEARING` 3 is out.** Its added FP rows are exactly 2, both on 0044 (f2447 `v2+pnp+trusted+inner` 16.2 m, f2223 `v2+pnp+mixed` 8.7 m): ranged PnP fits on fragments of a real, frame-clipped near gate, with wrong ranges. They are bad fits, not missed gates, and they are the whole of the +0.0003 FP and the -0.032 dJ. Its 144 other added rows sit on frames not all-gates-labelled (113 overlap a labelled instance, 31 none). Sheet `sweep/mb3_fp.jpg`.
- **`DET_V3_T_LOC_SIZE_AGREE_FRAC` 0.3 is out.** Alone on 0185 it moves the p95 cross-track 0.483 -> 0.592 m (window rule). **Open item, no further work:** the mechanism is not established.

**A defect found on the way, fixed: the chroma arm's same-blob test was `MERGE_IOU`.** With `DET_MERGE_IOU` 0.6 on top of chroma + guard, three chroma rows were published on the drone's own nose at the pad (0121 f8-9, 0128 f8; `v2+corners+mixed` `no_pose`, 10-13 m, boxes along the bottom edge): a flown row at IoU 0.52 stopped blocking them. This is **the second pad false-publication case**; the first is what `DET_V3_NF_PAD_SUPPRESS` targets (section 4b). **It would not have caught them, measured:** with `DET_V3_NF_PAD_SUPPRESS` on (the nf-pad base), the same rows came out (FP/frame 0.2435 -> 0.2442, the same +4 rows as without it); which clause of its rule lets them through was not traced. The fix is its own constant, `DET_V3_CHROMA_SAME_BLOB_IOU` 0.5, in both places the chroma rows meet a same-blob test (the v2 publish, `beeec13`, and the V1pV2 per-blob merge, `7c1bcf3`). Bit-identical at the defaults: `run.py check gollum_0185` SAME after each, and the nine flights' published-row digests SAME for arm-off and for chroma + guard; on inA too (chroma + guard's digest equals the pre-fix run's, 48129fdd568d0b2e). `test_chroma_same_blob.py` fails when either half is tied back to `MERGE_IOU` (checked).

**The two keys on that build** (`nine4/`, against the labels of the sha table above):

| measurement | result | bar |
|---|---|---|
| the two over chroma + guard, nine flights: dJ = dJr | **+0.0037 [+0.0024, +0.0051]** | dJ >= 0 |
| FP rows new over chroma + guard | **0** | unchanged |
| C6 over chroma + guard | +0.25 pp | |
| 0185 window rule, fixes/s / p95 / crossings | 47.72 / 0.485 m / 16 (OFF 47.34 / 0.483 / 16) | equal or better |
| 0185 accepted-rows containment | 0 | 0 |
| eight blur levels, window rule | fixes/s +0.22 to +0.47 over each level's OFF, p95 <= OFF on every level | |

The p95's +2 mm on the original was ruled noise (p50 and max unchanged). `DET_V2_FILTER_MIN_CONFIRMED` 3 alone changes nothing on 0185 and nothing on inA.

### The flights

The sweep uses ten flights:

- **0044**, which is the validation flight.
- **The eight largest course flights** whose `recall_inside_18m` is >= 0.95: 0127, 0133, 0129, 0128, 0121, frodo_0167, 0108 and 0124.

What is left out:

- Exposure tests, bench runs and box tests. "Gated flights" was read as course flights.
- **0185.** The sweep never touches it; it is scored once, at the end.

How the adapter was run on them:

- The full video, every frame, with each flight's own calibration. Gollum's flights before 2026-09-21 use the archived pre-recal intrinsics.
- Budgets at 0.
- The label `frame_id` equals the adapter's `frame_id`. An offset scan put C3's peak at 0 on 0127, 0129 and 0044.

The sha256 of each label parquet is recorded with every score.

### J and its terms

**J = C6 + 0.5 C3 + 0.5 IR − 100 FP/frame.**

- **C6 / C3** are the share of v==2 corners, at 1920 px, that an overlapping published row has in the same slot within 6 / 3 px.
- **IR** is the share of accepted instances (pnp, partial or carried) that some published row overlaps. A row overlaps an instance when their boxes meet IoU >= 0.3, or each box holds the other's centre, or the row's box, padded by max(8 px, 5 %), holds two of the label's corners.
- **FP** counts published rows that overlap no instance, on frames where every instance is accepted. Two kinds of row are not judged:
  - rows ranged >= 18 m, because the labels end at 18 m;
  - classical near-field rows on a frame-filling gate: a label at 0–3 m on the frame, or a box covering >= 60 % of it.
- **Monitors.** Those two kinds are monitored instead, as far rows/frame and nf rows/frame. Each has a bar of <= 1.1 x the A0 value, so that no configuration buys J by flooding publications nobody judges.
- **ΔJr** is J without its FP term, so that the pad rows do not dominate the ranking.
- **CIs** come from a paired block bootstrap: 30-frame blocks, the same resampled blocks for the base and the variant, 1000 draws.

### A0: V1pV2 scored on the labels

The pooled figures are over 36674 instances, 113788 corners and 5927 all-labelled frames.

| measure | A0 |
|---|---|
| J | −61.67 [−67.21, −56.23] |
| C6 / C3 / IR | 0.595 / 0.520 / 0.954 |
| FP/frame | 0.630 (3734 rows) |
| far / nf rows/frame | 0.783 / 0.397 |

**Where the FP comes from:**

- 3715 of the 3734 FP rows are classical near-field rows on the start pad, the floor mat or the tarp (section 4b).
- The 0133 spot-check found the other judged FP rows were a matching fault, partial labels whose box is a line. The padded corner test fixed it.

**By range:**

| range | C6 | C3 | IR |
|---|---|---|---|
| 0–3 m | 0.31 | 0.30 | 1.00 |
| 3–6 m | 0.70 | 0.68 | 1.00 |
| 6–10 m | 0.83 | 0.78 | 1.00 |
| 10–18 m | 0.58 | 0.53 | 0.99 |
| unranged partials | 0.45 | 0.34 | 0.93 |

**Fast turns:** the ω >= 150 °/s strata hold 22 instances in all. The sweep cannot speak to fast turns; the blur ladder covers that.

### The containment rules, and why there are two

**The nine-flight sweep: `binding_tp == 0` on every flight.** A violation is any of these on an A (base) row that overlaps an accepted label instance on a labelled frame:

- `missing`;
- `class`;
- `gate`;
- `reproj` worse than the base by more than 0.5 px.

Recorded as monitors on every config:

- `binding`: the same kinds on all published A rows;
- `binding_unlabelled_frame`;
- `binding_labelled_nolabel`: violations on a labelled frame whose A row overlaps no label. These are clutter, or a real gate the labels missed; label recall is about 0.92 of what is corner-possible;
- `strict`: containment.py's own 1e-6 rule;
- rows worsened by more than 0.1 px.

**The reasoning.**

- A moved shared threshold changes marginal blobs on every flight. Counted on all rows, it fails on rows that are FPs, and dropping an FP is the point of the sweep, not a regression.
- The trial showed this. DET_V3_T_MASK_RED_DOM_MARGIN 30 → 36 had 67–544 all-row binding violations per flight.
- **The honesty check:** for every stage-2 candidate, 10 stratified stills of its `binding_labelled_nolabel` rows are classified by eye as real gate, clutter or pad-floor. A candidate with any real-gate loss in that sample is not a candidate.

**The 1e-6 strict rule is kept only for arms that leave the shared parameters untouched:** the chroma arm, the guard fix and the pad arm. There it is the proof of a pure addition.

**The final 0185 gate is unchanged from the pad-arm ruling.** It has four parts:

- missing + class == 0 on map-accepted rows (matched + bearing), read on the full pairing;
- reproj within +0.5 px on those rows;
- the scoreboard equal or better over `[takeoff, t_last_off]`, OFF's last accepted fix; the post-fix drift is a monitor (see "How every number here was taken");
- crossings 16.

The all-rows count is reported beside it.


## 16. `V3_LEVEL`: V3 plus the two gravity arms, only under `--gate-upright level`

`--gate-detector V3_LEVEL` = V3 + `DET_V3_GRAVITY_POSE` + `DET_V3_GRAVITY_DROP_ONE` (reprojection bar 2.5 px, drop factor 3.0).
`PRESETS["V3"]` is unchanged. The arms solve a gate's pose from three or more refiner-confirmed corners and the frame's
vertical (`gate_gravity_pose.py`); the vertical exists only under `--gate-upright level`, so `seqlib.args` refuses the preset
without it (`detector_presets.REQUIRES`), at parse time (PREFLIGHT, and the replay's `build_detector`).

* The level vertical is turned through the pad's camera tilt, not the file's (`upright_for(..., tilt_delta_rad)`,
  `CameraGateSource.sync_tilt`). Before that fix V3 level stopped the 0185 closed-loop replay at crossing 9.
* `_v2_cap` rule 1 ("a bearing-only row on a blob that has a range-trusted one is dropped") does not count a GRAVITY pose
  (`gate_detector._v2_gravity_pose`, `V2Obs::gravity`): the bearing row may be a blob V1pV2 publishes whole (0185 frame 2838, a
  stacked pair merged into one blob: the lower gate gets a pose, 8.29 m against the label 8.03 m, the merged-blob bearing stays).
* Measured: `diagnostics/2026-10-16_v3_hardening_failure_cases/README.md` section 8.6. Rendered line, five sets: +372 ranged-ok,
  none lost; 0185 level: containment V3 -> V3_LEVEL 0, closed loop 16 crossings.

## 17. Exposure normalisation (`DET_V3_EXPOSURE_NORM`, in V3 since 2026-10-19)

A frame whose smoothed brightness map peaks above 185 is scaled down where it is brighter than 80, before every stage,
so the absolute colour thresholds scale with the light. 0185 peaks at 175 and is untouched: V3 publishes exactly what it
did on the full run (containment against V1pV2 unchanged, 0 new). On the indoor exposure variants V3 goes from
1040 / 948 / 858 / 785 / 572 / 389 accurate frames (0.1 to 16 ms) to 1268 / 1257 / 1181 / 1101 / 735 / 622 (the
learned net: 1252 / 1175 / 1107 / 1076 / 1141 / 1032); the sim racing line gains 2-4 frames per set and loses none.
Since 2026-10-22 a frame whose mean brightness is 128 or more is not scaled (`DET_V3_EXPOSURE_NORM_BELOW`): the
scaling had raised wrong frames on 8 of the 24 variants (4 ms 351 -> 396, 10 ms 377 -> 438); with the ceiling no
variant has more than with the arm off, accurate frames 1162 / 1060 / 1020 / 811 / 641 / 507 against the arm off's
1053 / 961 / 874 / 801 / 593 / 399. Diagnosis, numbers, cost and what is not done: [V3_EXPOSURE.md](V3_EXPOSURE.md).
