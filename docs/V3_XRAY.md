# V3 "x-ray" arm (C-A1a) and the refiner blur-bias experiment (C-A3-pre)

Track C of the learned-corner-detector plan: V3, the hardened classical detector. This note covers
two increments, measured on the held-out run Gollum 0185 (`Logs/gollum/0185_auto`, first_frame 30):

* **C-A1a**: the nested-gate "x-ray" recall CEILING as a switchable arm (`DET_V3_XR_*`, default off),
  and the first two of its acceptance gates;
* **C-A3-pre**: whether the corner refiner's half-contrast crossing is biased under motion blur, the
  number that decides whether C-A3 (a model-fit refiner) is worth building.

Environment for every number below: WSL Ubuntu-22.04, system python3 3.10.12, numpy 1.21.5, OpenCV
4.5.4, `native/build.sh --cuda 0`, branch `learned-detector-v3`.

## 1. What PQ2 already carried of the x-ray mechanism

The mechanism (archive repo, `tools/learned/DECISIONS.md` D-111 / D-113 and
`tools/replay/reports/v2_flights_2026-09-19/nested_candidate_mechanism.md`): a ring seen inside
another ring's opening is carved out of the near component and emitted as its own candidate
(`nested_in`), its outer square derived from the measured inner corners by 1/concentric_k, held by
3-of-10 persistence. On 0044 f1200-1240 it took the far gate from 22/41 to 39/41 frames emitted. Its
cost, measured on 0123: 76 of 77 nested fits had an opening truncated by the near frame, and their
yaw read p10/p50/p90 -43/+21/+34 deg against a near-frontal truth.

Nothing of it was deleted in PQ2; it was made unpublishable:

| piece | in PQ2 | where |
|---|---|---|
| the carve-out (D-113: ring fill >= 0.5, background gap <= 0.78) | on | `native/detector_v2/segment_v2.cpp` nested-emit loop |
| a centred hole too small to be the opening faces the nested witnesses (`nested_test_centred`) | on | `gate_v2_core.hpp` SegmentConfig |
| occlusion -> bearing-only (`nested_occlusion_bearing_only`, both call sites) | on: sets `occluded_sides` | `segment_v2.cpp` |
| the occluded candidate becomes a bare `far_bearing_only` placeholder (no corners) | on | `pipeline_v2.cpp` `corners_of` |
| ... which is published only with `DET_V2_FAR_BEARING` | **off** (0185 flew `far_gates_bearing: false`) | `publish_v2.cpp` `observation`, `gate_detector._v2_observation` |
| a nested candidate past `prune_max_range_m` 25 m or past the 4-candidate cap gets no corners | on | `pipeline_v2.cpp` |
| `strong_restore` (the grow may add a candidate, never remove one) | on | `segment_v2.cpp` |

On 0185 in every mode that is 1137 occluded placeholders on 640 frames, never published, many of
them with verdict `gate`.

## 2. The arm (`DET_V3_XR_*`, `flight_client/params.yaml`)

| key | default | meaning |
|---|---|---|
| `DET_V3_XR_ENABLE` | false | the arm |
| `DET_V3_XR_MAX` | 4 | x-ray candidates extracted per frame, largest first |
| `DET_V3_XR_GATES` | false | acceptance gates 1-2; off = the CEILING |
| `DET_V3_XR_EXPLAINED_MIN` | 0.85 | gate 1 bar |
| `DET_V3_XR_MIN_CONFIRMED` | 2 | gate 2: refiner-confirmed measured corners |
| `DET_V3_XR_FILL_MIN` | 0.35 | gate 2: own-ring pixels / predicted ring |
| `DET_V3_XR_CENTRE_TOL` | 0.10 | gate 2: diameter of the 2-of-N centres / predicted outer side |

They reach the C++ through the `speed` dict (`flight_client/gate_v2_native.py` `_SPEED_ENV`,
`config_load_v2.hpp` `speed_config_from`, `SpeedConfig::xr`); `DET_V2_SPEED=0` empties them with the
other speed knobs.

**An x-ray candidate** is one with `nested_in` or `occluded_sides` that publishes nothing today: an
occluded placeholder, or a nested candidate the range prune or the area cap kept out of the
extractor (never the sliver cut, never a spent CPU budget). With the arm on it is
(`pipeline_v2.cpp` `corners_of`):

1. corner-extracted WITHOUT counting against `max_candidates`, so it can push no other candidate out;
2. tagged `kXRAY` ("xray_bearing_only") as its first reason, its centre the opening centroid
   (`candidate_centre`), or with the gates on the median 2-of-N centre;
3. published **bearing-only**: method `v2+xray`, no pose, no normal, no corners, `range_trusted`
   false, range the size-implied `FX * 2.69875 / est_outer_side_px`; outside `DET_V2_MAX_BEARING` /
   `DET_V2_MAX_SIGHTINGS` (appended after them, so it cannot displace an existing sighting); the
   verified rule is the far-bearing one (verdict not `reject`, or `no_evidence`);
4. handed to the localize filter WITHOUT its pose, so the filter's tracks see what they saw before.

Both publishers carry it: `publish_v2.cpp` (`--native-det`, the adapter) and
`gate_detector._v2_observation` / `_v2_cap` / `_v2_localize` (the Python, which `run.py replay`
uses by default). The first arm-ON replay was run before the Python knew the tag and published the
x-ray candidates WITH a pose (+288 `v2+pnp+trusted+outer` rows in mapgate): a C++-only tag reaching a
publisher that does not read it. With both in place, every offered sighting of the arm-ON replay
(Python) joins the adapter's output (C++) exactly: 11377 / 11377 mapgate rows, 871 / 871 of them
`v2+xray` (gates on: 10532 / 10532, 26 / 26).

C++-only, as `far_bearing_only` is: the frozen `gate_*_v2.py` has no occlusion machinery and no speed
skips to rescue, so there is no Python reference of the pipeline half. The gates have one:
`flight_client/test_xray_native.py` `ref_eval` (numpy, the same pixel rule).

### Bit-identity with the arm off (meant bit-identical, proven)

With every `DET_V3_*` at its default:

| check | result |
|---|---|
| `run.py check gollum_0185` (Python publish), after each C++ change | SAME, four times (mapgate 10506 rows) |
| `run.py check gollum_0185 --native-det` (C++ publish) | SAME |
| `flight_client/test_frame_driver_native.py` | pass |
| adapter, every mode, arm off vs the adapter branch's reference parquet | containment 0 violations, 0 extras; summary identical (58143 rows, 11851 published) |

`test_frame_driver_native.py` and `test_gate_v2_native_defaults.py` fail when run in ONE pytest
process (a parameter read before an override: an ordering effect between the two files, neither
changed here); each passes on its own.

## 3. The ceiling on 0185

`tools/replay/v1pv2_frames.py` in every mode (4965 frames), each arm joined to its OWN replay
(`run.py one replay gollum_0185 --extra-args "--run-config X.yaml"`, the yaml's `params:` setting
the keys); `tools/replay/xray_ceiling.py` reads them. The far/occluded stratum, per published
sighting: range > 15 m, OR a v2 corner with vis 1, OR its bbox >= 50 % inside another published
sighting's opening.

| quantity | OFF | ON (ceiling) | ON + gates 1-2 |
|---|---|---|---|
| published / frame | 2.387 | 2.569 | 2.392 |
| stratum published / frame | 1.414 | 1.596 | 1.419 |
| frames with a stratum sighting | 3670 | 3782 | 3671 |
| v2 candidates / frame | 9.886 | 9.886 | 9.886 |
| x-ray candidates (frames) | 0 | 5236 (2517) | 129 pass the gates (101) |
| x-ray verdict gate / uncertain / reject | - | 849 / 41 / 4346 | 33 / 0 / 96 |
| x-ray published (frames) | 0 | 903 (630) | 26 (22) |
| stratum `matched` | 1668 | 1668 | 1668 |
| stratum `bearing` (x-ray of it) | 1857 | 1985 (91) | 1871 (11) |
| stratum `duplicate` (x-ray) | 713 | 1268 (558) | 725 (13) |
| stratum `ambiguous` (x-ray) | 678 | 709 (65) | 678 (2) |
| stratum `normal_tilted` | 806 | 806 | 806 |
| stratum `no_match` (x-ray) | 208 | 365 (157) | 208 (0) |
| stratum accepted (matched + bearing) | 3525 | 3653 (+128) | 3539 (+14) |
| **FP proxy: no_match / frame, all** | **0.080** | **0.111** | **0.080** |
| FP proxy: no_match / frame, stratum | 0.042 | 0.074 | 0.042 |
| x-ray accepted, by gate | - | 8:30, 3:19, 7:9, 2:8, 6:7, 4:7, 9b:6, 1:3, 10:1, 5:1 | 8:7, 7:3, 2:1 |

Of the 5236 x-ray candidates, 4412 are nested candidates the range prune / cap kept out and 824
occluded ones. What the ceiling says: the recall available behind other gates' openings on 0185 is
small, **+128 accepted stratum sightings (+3.6 %) for +157 no_match (+0.031 / frame, +39 %)**; of
the 903 published, 558 the fusion called `duplicate` (another sighting of the same gate on the
frame). It is not a shipping configuration.

Containment (`tools/replay/containment.py`, arm OFF as A): ON has 0 `missing`, 0 `class`, 0 `reproj`
and 22 `gate` violations; ON + gates 0 / 0 / 0 and 5 `gate`. Every one of them is the same detector
row (same method, range, IoU 1.00) given a different `map_gate` by the fusion, nearly all on
`ambiguous` / `duplicate` rows: 6 of the 20 frames share an x-ray publication (the joint assignment
saw one more sighting), the rest follow from the estimator having fused the extra bearings. The
detector output contains V1pV2's; the closed-loop association does not stay bit-for-bit.

### Containment against one replay (the rule, and the number)

`map_gate` is what the fusion made of a sighting. An arm that changes what the fusion is offered
changes its own replay, so joining each adapter to its own replay measures the fusion, not the
detector. **For an arm that changes fusion, both adapters are joined (`--replay-dir`) to the SAME
replay, the OFF one**, and containment is read from that. `v1pv2_frames.py` now records
`replay_dir` in its sidecar and `containment.py` refuses (exit 2) two parquets joined to different
replays unless `--different-replays` (`test_containment.py::test_refuses_two_replays`).

Re-run that way on gollum_0185 (A = OFF adapter on the OFF replay `check_off4`; bar 0):

| B (joined to the OFF replay) | violations (bar 0) | missing | gate | class | reproj | B's extras |
|---|---|---|---|---|---|---|
| OFF again (new columns `cand_restored`, `cand_nested_in`) | **0** | 0 | 0 | 0 | 0 | 0 |
| ON (`DET_V3_XR_ENABLE`) | **0** | 0 | 0 | 0 | 0 | 903 (864 unmatched, 29 not_fed, 10 not_offered) |
| ON + gates (`DET_V3_XR_GATES`) | **0** | 0 | 0 | 0 | 0 | 26 (26 unmatched) |

The 22 / 5 were the fusion relabelling; the detector output of both arms contains V1pV2's.

### Replay scoreboard

| | OFF (baseline) | ON | ON + gates |
|---|---|---|---|
| accepted fixes in flight (takeoff 107.0 s - LAND 265.3 s), / s | 44.56 | 45.35 | 44.64 |
| max gap between accepted fixes in flight | 9.30 s | 9.34 s | 9.30 s |
| max `lost_s` (assoc.csv, to STOPPED; the "18.2 s" of the baseline) | 18.25 s | 18.25 s | 18.25 s |
| time lost > 3 s in flight | 6.3 s | 6.4 s | 6.3 s |
| cross-track p50 / p95 / max | 0.153 / 0.992 / 4.014 m | 0.154 / 0.992 / 4.008 m | 0.152 / 0.992 / 4.012 m |
| crossings / final s | 16 / 206.2 m | 16 / 206.3 m | 16 / 206.2 m |

No scoreboard number moves past its noise: the 18.25 s gap is the end of the flight (last fix 256 s,
STOPPED 274 s), and nothing the arm adds lands there.

## 4. Gates 1-2 (`native/detector_v2/xray_v3.cpp`, `pipeline_v2.cpp:263`)

The predicted ring is a rectangle around the candidate's opening (else its bbox), each axis its own
measured length, an axis cut by the near frame (one side occluded) taking the other's, anchored on
the unoccluded side; outer = opening / concentric_k. Its pixels are classified: seen through the
near opening and red = own ring; outside the near opening (`xr_enclosing`: the larger candidate whose
opening holds >= 50 % of this bbox) and red = hidden by the near frame; off the image = hidden;
anything else = missing and unexplained.

* **Gate 1**: ring accounted for (own + hidden) >= 0.85. The literal "missing ring >= 85 % explained"
  (explained / missing) was built first and is still reported as `explained`: it refuses a whole ring
  with a few eroded pixels (missing tiny, none explained) and passed 7 of the 91 x-ray sightings the
  map accepted on 0185, so it was replaced (a behaviour change of the gate, stated before the re-run:
  more pass, the no_match share of what passes stays near 0 -- measured: 129 pass, 0 no_match).
* **Gate 2**: >= 2 refiner-confirmed measured corners (vis 2, not `derived`), fill (own / ring) >=
  0.35, and >= 3 measured corners whose 2-of-N centres (each pair of corners through the concentric
  model, a 2-point similarity) have a diameter <= 0.10 of the predicted outer side. The first rule,
  max distance from the median, read 0.088 on the scene with two corners on the near opening's edge
  (the 0123 failure) and passed it; the diameter reads 0.18 and refuses it.

How the gates sort the ceiling's x-ray candidates by what the map later did with them (arm ON):

| map status (ON) | n | accounted p50 | fill p50 | pass both | refused by gate 1 | gate 2: centre unstable | gate 2: other |
|---|---|---|---|---|---|---|---|
| bearing (accepted) | 91 | 0.84 | 0.79 | 10 | 55 | 17 | 9 |
| ambiguous | 65 | 0.84 | 0.79 | 2 | 34 | 25 | 4 |
| duplicate | 558 | 0.80 | 0.58 | 14 | 368 | 44 | 132 |
| **no_match** | **157** | 0.70 | 0.70 | **0** | 132 | 0 | 25 |
| not fed / not offered | 32 | 0.67 | 0.67 | 0 | 32 | 0 | 0 |
| unpublished (verdict) | 4333 | 0.49 | 0.46 | 103 | 4025 | 171 | 34 |

The two gates remove every no_match x-ray sighting and keep 10 of the 91 accepted ones. Synthetic
tests (`flight_client/test_xray_native.py`, 8 scenes against `ref_eval`, explained / accounted / fill
to 1e-12): a clean far gate, one cut by the near frame (a 38 px truncated hole: accounted 1.0), the
same with two corners on the near opening's edge (refused, unstable), half the ring missing in the
open (refused, gate 1), one confirmed corner (refused), a 4 px sliver visible (fill 0.346, refused),
no admitted opening (predicted from the bbox, passes), a 2 px eroded strip (explained 0, accounted
0.98, passes). Broken on purpose (red behind the near frame counted unexplained): 4 of the then 6
fail.

### Gates 3-6: TODO, with their hook points

| gate | what | hook |
|---|---|---|
| 3 | size-implied range >= 1.3 x the near gate's range | `pipeline_v2.cpp:265` (`xr_enclosing` already gives the near candidate `p`; its `out[p].pose->range_m` is extracted in the same pass) |
| 4 | 5-of-10 persistence, the bearing gyro-warped between frames within 1.5 deg | `publish_v2.cpp:264` / `:304` (the x-ray list, before it is appended) and `gate_detector.py:6187` (`return obs + xr`); stateful across frames, and the gyro must come in as an ARGUMENT of `V2Publisher::publish` (`publish_v2.cpp:202`) via `FrameV1pV2::frame` (`frame_v2.cpp:395`) and `GateDetector._v2_published` (`gate_detector.py:6116`) |
| 5 | verdict features for a cut ring | `verdict_v2.cpp:506` (`Judge::judge`, which sees the kXRAY GateCorners) and the x-ray branch of `v2_verified` (`publish_v2.cpp:77`) |
| 6 | the map as an id hint only | `flight_client/map_fusion.py:538` (`offer`; the sighting is built bearing-only at `:562`): a `v2+xray` sighting may name a hypothesis, never fix a position on its own |

## 5. C-A3-pre: the refiner's crossing under motion blur

`tools/replay/refiner_blur_bias.py` on the arm-OFF adapter output, map-`matched` sightings only
(v2 and classical), every side of every matched square: profiles sampled the refiner's way
(`corners_refine.cpp edge_crossings`: half-width clamp(0.02 x arm, 8, 24) px, plateaus the medians of
the outer quarter, half-contrast crossing, contrast >= 25 on R - max(G, B)). Each profile's crossing
is found twice on the same pixels: on the 8-bit image (the refiner) and after the sRGB EOTF per
channel (the linearised re-fit; a box blur in linear light leaves the linear ramp symmetric about the
true edge, so the difference is the bias). Sign: **positive = displaced toward the darker side** in
luminance. Image speed from the gyro (`fc_imu.csv`, 16.4 counts per deg/s) as rotational flow at the
edge's midpoint, `L_perp` = speed across the edge x exposure.

**The exposure of 0185 is not recorded** (meta.json has no camera properties); the tree's flight
profile (`onboard/sysid_logger.yaml`) pins 2 ms, which is used. The edges' own linear 10-90 % width
against edge speed implies ~3.0 ms (2.41 px per px/ms; a box of t ms gives 0.8 t), on a narrow
speed range. **Which number the table below assumed: 2 ms** (`sysid_logger.yaml`); the edges implied
about 3 ms; the blur agent, from edge widths flat against rate in its synthesis, finds under 1 ms. The
`L_perp` column scales linearly with whichever is right; the bias columns do not depend on it.

**0185 never reaches the regime of the hypothesis.** Over the flight |omega| is p50 10.8, p90 38.9,
p99 59.8 deg/s; 0.25 % of IMU samples exceed 150 deg/s. On the matched frames the largest is 62
deg/s and `L_perp` is at most 2.0 px (p99 1.25 px).

| |omega| deg/s | edges | median L_perp px | toward darker, mean | median | sd | darker side = background | linear 10-90 width | v2 cands (PnP) | PnP `thin` mean / median px |
|---|---|---|---|---|---|---|---|---|---|---|
| 0-50 | 18914 | 0.11 | +0.216 | +0.222 | 0.406 | 51 % | 4.75 px | 477 | -1.673 / -0.052 |
| 50-150 | 584 | 0.63 | +0.269 | +0.252 | 0.346 | 42 % | 5.25 px | 16 | +0.374 / +0.130 |
| 150-300 | 0 | | | | | | | 0 | |
| > 300 | 0 | | | | | | | 0 | |

Fit over all edges: toward_dark = 0.020 x L_perp + 0.214 px (r = 0.012); the hypothesis is a slope
of 0.28. Inner sides +0.085 px, outer sides +0.263 px.

Since the flight cannot reach 300 deg/s, the model was tested on 0185's own still edges (|omega| <
50, every 10th: 1887 edges): the B, G, R profiles taken to linear light, box-blurred by L px along the
normal, re-encoded, and the refiner's crossing compared with the blurred linear one.

| L px | toward darker, mean | median | added over L = 0, mean | median | 0.28 L |
|---|---|---|---|---|---|
| 0 | +0.282 | +0.296 | 0 | 0 | 0 |
| 2 | +0.362 | +0.399 | +0.080 | +0.074 | 0.56 |
| 4 | +0.515 | +0.583 | +0.233 | +0.232 | 1.12 |
| 6.6 | +0.769 | +0.882 | +0.487 | +0.500 | 1.85 |
| 10 | +1.150 | +1.258 | +0.869 | +0.877 | 2.80 |

Slope of the added bias through the origin: 0.079 px per px of blur.

What it says, with the bar next to it:

* **The 0.28 L model does not hold.** The blur-added bias is 0.04 L at 2 px, 0.074 L at 6.6 px
  (the 300 deg/s, 2 ms case: **+0.49 px, against the model's 1.85 px**), 0.087 L at 10 px. It grows
  faster than linearly because the edge already carries ~4.75 px of 10-90 % width from the optics,
  the demosaic and the resize, and a short box adds little asymmetry to a ramp that wide.
* **There is a static gamma bias of +0.22 px (flight) / +0.28 px (synthetic L = 0) toward the darker
  side** that has nothing to do with motion. The darker side is the background on 51 % of edges and
  the ring on the rest, so it is not one sign over a gate: outer sides +0.26, inner sides +0.09.
* On flights like 0185 the motion-blur part is +0.05 px between the two bins (L 0.11 -> 0.63 px),
  consistent with the synthetic curve and an order below the corner noise (sd 0.35-0.41 px per edge).
* The PnP readout (`thin`, inner minus outer outward residual) is inconclusive: its mean is dominated
  by a few bad fits (-1.67 mean, -0.05 median at rest; 16 candidates in the 50-150 bin).

**For C-A3:** at 0185's speeds the refiner's blur bias is not worth a model-fit refiner. At 300 deg/s
and 2 ms the measured total is ~+0.8 px toward the darker side (0.3 static + 0.5 blur), not ~1.8, on
the assumption that the ISP's tone curve is sRGB; if C-A3 is pursued, the cheaper first step is to
take the crossing on linearised pixels -- under the sRGB assumption that removes the static term and
the blur term together (it is this measurement's own reference, so the claim is only as good as the
tone-curve assumption). Not measured: a real flight above 150 deg/s, the
IMX477 ISP's actual tone curve, the exposure 0185 flew.

## 5b. `DET_V3_REFINE_LINEAR`: the crossing on linearised pixels (behaviour change, off by default)

What it does: `CornerConfig::refine_linear` (`gate_v2_core.hpp`) makes `RefineCtx` build its crop's
red dominance from tone-linearised channels, `lin = 255 (beta + (1 - beta) (y/255)^gamma)`, instead
of the 8-bit `dom_frame` (`corners_refine.cpp` `red_dominance_linear_f32`, a 256-entry LUT). gamma
1.241 and beta 0.0153 are copied, with the source named in the code, from
`tools/learned/augment/sensor.py` (`fit_tone`) on `learned-detector-blur` @31428d0. Only v2's per-corner
refiner sees it; the mask, the verdict, the classical detector and v2's complete-blob outer quad (v1's
refine) do not. `ref_min_contrast` (25) is then in linear units. Params key `DET_V3_REFINE_LINEAR`.

Bit-identity with it off (meant bit-identical, proven): the same commit promoted the refiner's
constexprs to `CornerConfig::ref_*` with the same values; `run.py check gollum_0185` SAME (off5).

Expected delta, stated from the readout before the run: v2 edges move toward the lighter side by the
measured gamma-vs-linear offset of the same edges (+0.05 px on average under the fitted curve, below),
classical edges not at all.

**The fitted curve shrinks the bias the section-5 table reported.** Section 5 found the crossing
against the sRGB EOTF; re-found against the fitted curve (gamma 1.241 is far milder than sRGB's
~2.2), on the same edges (`refiner_blur_bias.py --tone fitted`), the static offset is +0.052 px mean
(+0.042 median) toward the darker side at 0-50 deg/s, against +0.216 under sRGB. The section-5
numbers were a property of the sRGB assumption.

Measured on 0185 (adapter joined to the OFF replay; `line_vs_linear` = where the refiner's own edge
(the uv8 / corners4 line) sits from the fitted-linear crossing, toward the darker side; bar for
"after": 0 for v2, unchanged for classical). 18580 of the 18914 section-5 edges at 0-50 deg/s are
present in both runs:

| source / square | edges | gamma - linear crossing | edge vs linear crossing, OFF | ... with `DET_V3_REFINE_LINEAR` | moved | edges that moved |
|---|---|---|---|---|---|---|
| classical, inner | 2036 | +0.003 | -0.030 | -0.030 | +0.000 | 0 % |
| classical, outer | 12202 | +0.062 | +0.042 | +0.042 | +0.000 | 0 % |
| **v2, inner** | 2642 | +0.026 | +0.033 | **+0.009** | -0.024 | 100 % |
| **v2, outer** | 1702 | +0.074 | +0.084 | **+0.028** | -0.055 | 99 % |
| all, 0-50 deg/s | 18582 | +0.052 | +0.036 | +0.028 | -0.008 | |
| all, 50-150 deg/s | 576 | +0.067 | +0.043 | +0.039 | -0.004 | |

The v2 edges moved by the predicted amount (outer -0.055 for a predicted 0.074, inner -0.024 for
0.026) and classical not at all. The residual +0.009 / +0.028 is the refiner's line fit against the
readout's mid-60 % medians, not tone. PnP `thin` (inner minus outer outward residual): median -0.043
-> +0.019 px over 493 / 464 candidates; the mean is dominated by a few bad fits (-1.61 / -1.66).

Containment, LIN against OFF on the same replay: **985 violations** (36 missing, 10 class, 939
reproj; bar 0). The reproj ones are the strict per-row bar: the increase is median 0.061, p90 0.326
px. Over all 2148 paired v2 posed rows the reprojection changes by -0.026 mean / -0.010 median (942
worse, 1180 better). A shift of 0.01-0.05 px is a real but small correction; it does not pass the
containment bar as it stands and is not proposed for the default.

## 5c. V1pV2 on the photometric variants (166-frame sample, `0185_auto~out{A,B,C,D}`)

Pixels: the photometric agent's PNGs (`Sulimo-photo/tools/learned/data/variants/`, file frames
every 30 from camera frame 30); `orig` is the same 166 frames of the original, exported losslessly
and run the same way, so the sparse cadence (the localize filter's 2-of-10 window sees one frame in
30) is common to all five. The gates: the OFF adapter's published `matched` rows on those frames
(full run, OFF replay), 168 of them; a variant keeps a gate when it publishes a row at IoU > 0.5.
`matched share` = published rows overlapping a gate / published rows. A lost gate's stage is where
its best overlapping candidate (IoU > 0.3 or centre inside) died: no candidate at all = mask (if the
mask rule R - max(G,B) >= 30, R >= 45 keeps < half its original share of the box) else segment; a v2
candidate without a pose = corners; posed but not `gate` = verdict; `gate` but refused = localize.

| variant | sun / EV / sky | published / frame | matched share | gates kept | lost at mask / segment / corners / verdict / localize | verdict pass, posed v2 on the gates | verdict pass, all posed v2 |
|---|---|---|---|---|---|---|---|
| orig | - | 2.24 | 49.5 % | 168 / 168 (100 %) | 0 / 0 / 0 / 0 / 0 | 88.7 % of 230 | 71.4 % of 447 |
| outA | sun, 0..+1, clear | 1.83 | 37.6 % | **107 / 168 (64 %)** | 3 / 0 / 12 / 24 / 22 | **39.8 %** of 261 | 38.1 % of 402 |
| outB | sun, -0.5..+0.5, clear | 1.94 | 49.7 % | 147 / 168 (88 %) | 0 / 1 / 7 / 7 / 6 | 64.9 % of 333 | 57.8 % of 422 |
| outC | no sun, overcast | 2.17 | 50.4 % | 168 / 168 (100 %) | 0 / 0 / 0 / 0 / 0 | 93.4 % of 228 | 77.3 % of 396 |
| outD | sun, 0..+1, clear | 1.78 | 36.1 % | **102 / 168 (61 %)** | 6 / 0 / 19 / 21 / 20 | **51.3 %** of 279 | 42.6 % of 460 |

Where the gate is lost: **the cause is the mask, the stage it dies at is downstream.** A candidate
almost always survives (9 of 150 losses have none), but from a starved mask: the mask rule's share of
the gate's box, variant over original, is a median **0.36 / 0.37 / 0.33 on the lost gates** of outA /
outB / outD against 0.79 / 0.76 / 0.87 on the kept ones (outC 0.98) -- the photometric agent's ~40 %
of ring pixels at 0 EV, the shaded ring under the R >= 45 floor. The fragment that is left then fails
corners, verdict or the filter about equally. Risk R6 (the verdict on outdoor light): the verdict pass
rate on the gates falls from 88.7 % to 39.8-64.9 % under sun and is unchanged under overcast (93.4 %).
The blur variants (`~k{2,3,4}`) were not on disk when this was run.

## 5d. The three PQ1 open defects, in PQ2's code and on 0185

Read off the OFF adapter joined to the OFF replay (`v1pv2_frames.py --replay-dir check_off4`, 4965
frames, the C++ publish path the board runs under `DET_V2_PIPELINE`), with two new adapter columns
`cand_restored` (the candidate's trace has `strong-restore`, `segment_v2.cpp:1609`) and
`cand_nested_in`. Script: the scratchpad's `defects.py`; the numbers below are its output.

| defect | present in PQ2? | on 0185 |
|---|---|---|
| **`filter_v2` colour guard** (PQ1 TRACE_COURSE_RUN_2026-09-21 item 7) | **yes** | **169 v2 rows on 161 frames (3.2 %)** refused by the colour block: 152 `no_colour_stats`, 17 `ring_not_red` (frac 0.53-0.60 against 0.60). All 169 `verdict gate`, pose trusted, pose range <= 18 m. 161 of them are covered by another publication of the same blob (IoU > 0.5, the classical fit through the V1pV2 merge); **8 frames** lose the gate outright (median pose range 14.1 m). |
| **restored-and-grown duplicates** (PQ1 far_no_candidate.md §5, "+22 range jumps") | **yes, both representations are published; the range-jump symptom is not seen on 0185** | **503 same-frame pairs on 417 frames (8.4 %)** where a strong-restored and a grown v2 candidate, overlapping (IoU > 0 and one centre inside the other's box), are BOTH published; 122 of them at IoU <= 0.5, the PQ1 condition under which neither suppresses the other. The fusion calls one of the two `duplicate` in 369 of the 503. Across frames, 132 matched-track hand-overs restored <-> grown within 2 frames, median range change 0.6 % and **0 above 10 %** -- the PQ1 jumps (46 % of its +22) do not reproduce here. |
| **`DET_V2_FILTER_DEDUP` false** | **yes** (`params.yaml:158`, `gate_detector.localize_config`) | **381 frames** carry two published v2 sightings at IoU > 0.5. Turning it on (`--param DET_V2_FILTER_DEDUP=1`, joined to the OFF replay) changes the v2 publications on **318 frames (6.4 %)**, 2793 -> 2483 v2 rows; containment against OFF: 349 violations (316 `missing`, 33 `class`, bar 0), so it is not a free change -- the dedup sometimes keeps the weaker of the pair. 900 frames have a row the fusion calls `duplicate` (1166 rows, 459 of them v2). |

Why the colour guard still fires, in PQ2's code: the Python filter skips the whole colour block
when every threshold is neutralised (`gate_localize_filter_v2.py:210` `colour_tests_active`,
`:262`), and `gate_detector.localize_config` neutralises all four. The C++ filter has no such skip:
`filter_v2.cpp:288-327` runs the block whenever an image is passed, refuses `no_colour_stats` when
`red_ring` is not finite, and `ring_not_red` (`filter_v2.cpp:231`) tests the C++-only
`LocalizeConfig::ring_red_frac_test` / `ring_red_frac_min` (`gate_v2_core.hpp:1056-1057`), which
`gate_v2_native._LOC_FIELDS` does not carry, so nothing on the Python side can turn it off. Not
fixed here (it is a flight-path behaviour change: +8 frames of v2 fixes on 0185, and the 161
covered rows would add a second publication per blob).

**The duplicate pairs and `DET_V2_FILTER_DEDUP`: no change** (decision 2026-10-10); the numbers
above are the record.

### `DET_V3_FILTER_COLOUR_GUARD_FIX` -- candidate default for the flight stack (owner's call)

`LocalizeConfig::colour_guard_fix` (C++-only, `filter_v2.cpp`): the C++ filter skips its colour
block when every colour threshold is neutralised, by the Python's own sentinels
(`colour_tests_active`). Off = the flown behaviour; `run.py check gollum_0185` SAME with it off.
Expected delta stated first: the 169 refused rows published, 8 frames regain their gate.

Measured on 0185 (adapter joined to the OFF replay for containment; to its own replay
`rep_guard` for map_status):

| | expected | measured |
|---|---|---|
| the 169 colour-refused rows | published | 142 now pass the filter; 27 are then refused by `persistence` (the window had not seen them); **all 169 are covered by a publication** |
| frames that regain the gate | 8 | **8** |
| containment vs OFF, same replay (bar 0) | 0 | **1**: frame 1856 published two v2 representations of one blob (7.3 m pose-untrusted and 9.2 m `no_colour_stats`); with the fix the 9.2 m one passes ranged and the publish gate keeps one per blob, so A's second row has no partner. A consolidation, not a lost gate. |
| extra publications, own replay | | 73: 61 `matched`, 5 `no_match`, 2 `duplicate` (v2); 4 `duplicate`, 1 `no_match` (classical) -- **+0.0012 no_match / frame** |
| replay scoreboard (OFF -> fix) | | fixes/s 44.56 -> 44.88; lost (> 3 s) 6.3 -> 5.7 s; cross-track p95 0.992 -> 0.943 m; final s 206.2 -> 207.5 m; crossings 16 = 16 |

The Python mirror and the C++ publish path agree on it row for row (the adapter joined to
`rep_guard`: 0 unjoined). On the photometric sample it changes nothing (the same gates kept).

## 5f. `DET_V3_SEG_CHROMA`: the shaded ring (illumination-invariant segmentation arm)
**Superseded in cost by the cheap arm (`e6f3f56`, docs/V3_CANDIDATE.md section 2):** a frame gate, the changed components only and a per-frame cap take det_ms from x 1.49 to x 1.15-1.18 of OFF, with the sample presets within 1 gate of the numbers below and containment still 0. The tables below are the first (C7) arm's.

**The law.** In segmentation's hysteresis (`segment_v2.cpp hysteresis_mask`) the strong mask grows
into a weak test that needs R >= 80 (and the strong mask R >= 45): absolute levels, which the
shaded side of a sunlit ring falls under. With the arm on, a pixel also joins the weak test when,
on tone-linearised channels (the fitted curve, `tone_lut_v3`), r = R/(R+G+B) >= 0.55, |hue| <= 25
deg about red, and R - max(G, B) >= 4 sigma with sigma^2 = a R + a max(G, B) + 2b, a = 1.82e-2,
b = 0 (sensor.py's fitted 0185 noise, learned-detector-blur 31428d0). The flown dominance tests
stay: the strong mask is untouched and a weak component survives only if it holds a strong pixel.
`SegmentConfig::chroma_*` (C++-only), `DET_V3_SEG_CHROMA` (+ `_R_MIN`, `_HUE_DEG`, `_NOISE_K`).
The pixel study that chose 0.55 / 25 / 4 (ring pixels kept, variant; strong+weak alone in brackets):
outA 0.92 (0.78), outB 0.86 (0.86), outC 0.98 (0.97), outD 0.91 (0.75).

**Containment by construction -- at the candidate, not at the mask.** Built first as a mask
change, it failed containment badly: on the full 0185, 943 violations (210 missing, 697 reproj;
r >= 0.62 still 686, r >= 0.70 still 453). A grown mask moves every blob's outline, so every
corner, verdict and reprojection downstream moves with it, and half of them get worse. Nor is the
final segmentation mask a strict superset (146 px on 3 of 166 original frames, from the
component-level rejections after the hysteresis; `tools/replay/v3_mask_superset.py`). So the arm
is a SECOND segmentation whose candidates are ADDED after the flown ones
(`PipelineV2::segment`, tagged `kV3CHROMA`): every flown candidate, its mask, its corners and its
filter track are exactly as before; the added candidates are outside the candidate cap and the
CPU budget, go through their own localize filter, and are published only where no published
flown v2 sighting is the same blob (bbox IoU > `DET_MERGE_IOU`); the stacked-pair demotion reads
flown candidates only. Python mirror in `gate_detector` (`_v3_chroma`): the adapter joined to the
arm's own replay has 0 unjoined rows.

**(a) The original frames.** SAME off. Full 0185, adapter joined to the OFF replay: **containment
0** (bar 0), 359 extra publications. On the arm's own replay: **no_match 0.0798 -> 0.0844 / frame,
+0.0046 (bar <= +0.01)**; the 359 extras are 145 bearing, 77 ambiguous, 50 normal_tilted, 46
duplicate, 23 no_match, 17 matched. Scoreboard OFF -> arm: fixes/s 44.56 -> 45.29, lost (> 3 s)
6.3 -> 7.0 s, cross-track p95 0.992 -> 1.033 m, crossings 16 = 16. **det_ms** (adapter wall per
frame, OFF and arm run side by side, the same contention): median 33.8 -> 50.5 ms, p90 54.9 ->
73.9, p99 79.1 -> 108.7 -- the second segmentation plus the added candidates' extraction, which
the CPU budget does not cap. On the original 166-frame sample: 168/168 gates, 2.31 published/frame
(2.24 OFF).

**(b) The presets** (the 166-frame samples; the stage a lost gate died at, as in 5c):

| variant | gates kept OFF -> arm | published / frame | matched share | lost at mask / segment / corners / verdict / localize | verdict pass, posed v2 on the gates |
|---|---|---|---|---|---|
| orig | 168 -> 168 | 2.24 -> 2.31 | 49.5 -> 48.0 % | 0/0/0/0/0 | 88.7 -> 85.4 % |
| outA | **107 -> 151 (64 -> 90 %)** | 1.83 -> 2.37 | 37.6 -> 41.2 % | 0 / 0 / 1 / 9 / 7 | 39.8 -> 50.4 % |
| outB | 147 -> 148 (88 %) | 1.94 -> 1.96 | 49.7 -> 49.5 % | 0 / 1 / 7 / 7 / 5 | 64.9 -> 66.2 % |
| outC | 168 -> 168 | 2.17 -> 2.30 | 50.4 -> 47.8 % | 0/0/0/0/0 | 93.4 -> 92.5 % |
| outD | **102 -> 148 (61 -> 88 %)** | 1.78 -> 2.41 | 36.1 -> 38.2 % | 1 / 0 / 7 / 6 / 6 | 51.3 -> 51.0 % |

**Against the bar** (outA / outD gates kept >= 90 % at <= +0.01 no_match / frame on the original):
outA **meets it (90 %)**, outD **misses by 2 gates (88 %)**; the FP cost meets it (+0.0046). The
order the arm took to get here, each step measured: mask change 89 / 88 % but 943 violations;
candidates added only where no flown candidate overlapped 64 / 62 %; with the added candidates
outside the cap 83 / 82 %; added unless pixel-identical 84 / 82 %; blocked only by the same blob
90 / 88 %. outB's losses are not shading (the arm does not move it: EV -0.5..+0.5).

**Is the verdict's own colour now the limit? No.** The verdict losses left are `no_hole` (outA 9,
outD 6, outB 6): segmentation found no admitted opening, a geometric test. The verdict's red tests
(`printed_on_red`, red outside the ring) account for 1 loss (outB). A `DET_V3_VERDICT_CHROMA` arm
would buy at most that one gate, so it was not built. The localize losses on the sample (outA 7,
outD 6) are mostly `no_pose` and `persistence`; persistence is inflated by the sample's 30-frame
cadence (the 2-of-10 window sees one frame in 30) and needs the full eval-span sets to be read.

## 5g. V1pV2 on the blur variants (`0185_auto~k{2,3,4}`, `~t2ms`, file frames 1200-1500)

From the blur worktree (`external-training-data/tools/learned/data/variants/`, 301 contiguous frames each);
`orig` = the same frames of the original. Gates: the OFF full run's published matched rows there, 245.

| variant | blur L_max px median / p90 / max | gates kept | published / frame | matched share | verdict pass, posed v2 on the gates | confirmed corners per paired v2 sighting | common corner shift median / p90 px |
|---|---|---|---|---|---|---|---|
| orig | - | 245 / 245 | 1.00 | 85.3 % | 93.6 % of 313 | - | - |
| k2 | 0.05 / 0.23 / 0.27 | 245 / 245 | 1.00 | 85.3 % | 93.3 % | 5.48 -> 5.50 | 0.021 / 0.201 |
| k3 | 0.10 / 0.46 / 0.55 | 245 / 245 | 1.00 | 85.3 % | 92.2 % | 5.59 -> 5.59 | 0.047 / 0.330 |
| k4 | 0.14 / 0.68 / 0.82 | 245 / 245 | 1.00 | 85.3 % | 92.5 % | 5.59 -> 5.63 | 0.051 / 0.431 |
| t2ms | 0.91 / 4.33 / 5.22 | 245 / 245 | 0.99 | 85.9 % | 94.1 % | 5.59 -> 5.61 | 0.141 / 0.923 |

**No gate is lost at any k, nor at 2 ms.** The corner-stage question (window, contrast or line
fit) has no lost gate to answer it on; the window cannot bind -- the largest blur, 5.2 px at 2 ms,
is under the refiner's smallest half-width (8 px) -- and "edges not measurable" per sighting moves
by at most +0.02. These variants carry t_exp 0.1 ms (the blur agent's estimate) times k; at that
exposure blur is sub-pixel. On this evidence a blur arm is not justified. With the chroma arm on
the blur set is unchanged too (245/245 everywhere).

## 5h. Sweep harness (C-A2): `flight_client/v3_tune.py`, `tools/replay/v3_sweep.py`

The tunables: 38 `DET_V3_T_*` params.yaml keys, all null by default (null = the stage's own value,
the same object and no extra dict key, so off is bit-identical: SAME above), applied in
`gate_v2_native.config` (the native path the board and the replay run) and, for the localize stage,
in `gate_detector.localize_config`: mask 3 (v2's strong mask only), segment 10, corners 12 (5
dataclass fields + 7 refiner constants now in `CornerConfig::ref_*`), verdict 10, localize 3; plus
10 existing flight keys (`DET_V2_FILTER_*` 6, the merge's `DET_MERGE_IOU`, `DET_MERGEGUARD_ASPECT`,
`DET_V2_MAX_SIGHTINGS`, `DET_V2_MAX_BEARING`) = 48 swept. Frozen: `LOC_MAX_RANGE_M`, the geometry
(inner/outer, `concentric_k`), the rule booleans. `test_v3_tune.py` checks every recorded default
against its dataclass / header / mask_config (broken on purpose: a 0.30 `band_tol` fails it).

`v3_sweep.py score --base B --cand C`: J = C6 + 0.5 C3 + 0.5 IR - 100 FP/frame per stratum (positive
range 0-6, 6-10, 10-18, 18+ m) with block-bootstrap CIs (30-frame blocks, 1000 resamples), plus the
hard constraints, containment against the base (same replay) and the per-frame `det_ms` (a new adapter
frames column) median / p99 -- reported, never folded into J. Budget `DET_V2_BUDGET_MS=0` in every run.
Proxies until labels: positives = the base run's published rows the OFF replay called matched or
bearing; FP = a candidate row whose partner in the base is `no_match`, or that has no partner (a new
publication the proxy cannot vouch for). `v3_sweep.py oat` runs each of the 48 at default x 0.8 and
x 1.2 (an integer at least +-1).

**Dry run, file frames 1200-1500 of 0185** (300 frames; base: 298 published, 52 of them v2; 263
positives; J_base -1.333 = 2.0 - 100 x 10 FP / 300 frames). Sensitivity = max |J - J_base|:

| top 5 | sensitivity | J at -20 % / +20 % | containment (bar 0) |
|---|---|---|---|
| `DET_V2_MAX_BEARING` (2) | 1.983 | +0.650 (1) / -1.333 (3) | 8 / 0 |
| `DET_V3_T_SEG_HYST_DOM_MARGIN` (10) | 0.670 | -2.003 / -1.670 | 4 / 8 |
| `DET_V3_T_MASK_RED_DOM_MIN_R` (45) | 0.342 | -1.338 / -1.675 | 78 / 85 |
| `DET_V3_T_SEG_OPENING_CENTRE_TOL` (0.15) | 0.333 | -1.333 / -1.667 | 0 / 1 |
| `DET_V3_T_SEG_BAND_TOL` (0.25) | 0.333 | -1.338 / -1.667 | 1 / 1 |

(next: `SEG_HYST_MIN_R` 0.321, `MASK_RED_DOM_MARGIN` 0.308.) **Bottom: 31 of the 48 move J by exactly
0** at +-20 % on this slice -- every verdict threshold, the localize filter's six `DET_V2_FILTER_*`
and two `LOC_*` (`SIZE_AGREE_FRAC`, `STRONG_FIT_PX`), `DET_MERGE_IOU`, `DET_V2_MAX_SIGHTINGS`, `REF_HALF_W_FRAC`, `REF_HALF_W_MAX`,
`COR_TRUSTED_REPROJ_PX`, `COR_REFINE_MAX_SHIFT_FRAC`, `COR_LINE_EPS_PX`, `MASK_CHROMA_MIN`, `SEG_MIN_AREA_PX`,
`SEG_OPENING_MIN_FRAC`, `SEG_ANNULUS_MIN_FILL`, `SEG_MAX_ASPECT_WITH_HOLE`, `SEG_SIGNAGE_MIN_SOLIDITY`;
the next least are `COR_LINE_MIN_RUN_PX` 0.0005 and `COR_DEMOTE_REPROJ_PX` 0.003. The knobs do bite
(an extreme `VER_HOLE_FRAC_LO` 0.5 turns 160 of 162 v2 `gate` verdicts on frames 1200-1300 into
`uncertain`), but on this slice V1pV2 publishes mostly classical rows and the proxy positives are the
base's own publications, so a v2-stage change rarely reaches J.

How to read it: **no sensitivity here is resolved.** Every CI is about [-6, +2] wide, set by the
-100 x FP term on 10 FP rows in 300 frames; the largest move (MAX_BEARING 2 -> 1, removing bearing
FPs) is inside it. Containment moves where J does not (`MASK_RED_DOM_MARGIN` 139 / 114 violations at
J -1.03 / -1.35). The `det_ms` figures of the dry run ran 8 adapters at once and are contention, not
latency; a latency constraint needs `--jobs 1`. Ready for labels: replace `positives()` and `is_fp()`.

## 6. Not done

* Gates 3-6 (above, hooks named). Gates 1-2 are tested on synthetic scenes and measured on one run.
* No flight; no board build; the CUDA build of the module was not run with the arm on (`--cuda 0`
  only).
* The ceiling is 0185 only; D-113's 22/41 -> 39/41 is 0044 and was not re-measured here.
* The refiner experiment could not bin above 62 deg/s on 0185; the 150-300 and > 300 deg/s rows are
  empty, and the model was tested synthetically instead. The exposure is assumed (2 ms), the tone
  curve assumed sRGB (5b re-measures against the fitted curve).
* The sweep has not run on labels (none exist) or with Optuna; the dry run is one 300-frame slice.
* `DET_V3_REFINE_LINEAR` and `DET_V2_FILTER_DEDUP` were each measured on 0185 only; neither passes
  containment as it stands. The colour-guard defect is measured, not fixed.
* The blur variants were not on disk; the photometric table is the 166-frame sample.
* The dedup arm's adapter run exited 139 at teardown after writing its output (the same
  unexplained teardown crash as below). One bounded attempt to catch it (2026-10-10): neither gdb
  nor catchsegv is installed in the WSL image, so the same full dedup run was repeated once under
  `python3 -X faulthandler` (PYTHONFAULTHANDLER=1); it exited 0 with complete output, so there is
  no frame to report. Not reproduced, recorded and left.
* DET_V3_SEG_CHROMA: outD 88 % against the 90 % bar; det_ms +16.7 ms median (no budget on the
  added candidates); the presets are the 166-frame samples (the full eval-span sets were being
  written during this work).
* One adapter run with the gates on exited 139 at interpreter teardown after writing its complete
  output (its summary matched); a re-run exited 0. Not reproduced, not explained.

## Reproduce

```
python3 tools/replay/run.py check gollum_0185                                  # arm off: SAME
python3 tools/replay/run.py one replay gollum_0185 --out R_ON --frames-fed R_ON.frames_fed.csv \
    --extra-args "--run-config xr_on.yaml"                # xr_on.yaml: params: {DET_V3_XR_ENABLE: true}
python3 tools/replay/v1pv2_frames.py gollum/0185_auto --out A_ON --replay-dir R_ON \
    --param DET_V3_XR_ENABLE=1 --summary
python3 tools/replay/xray_ceiling.py A_OFF/0185_auto.parquet A_ON/0185_auto.parquet A_G/0185_auto.parquet --names off,on,gates
python3 tools/replay/containment.py A_OFF/0185_auto.parquet A_ON/0185_auto.parquet
python3 tools/replay/refiner_blur_bias.py gollum/0185_auto --frames A_OFF/0185_auto.parquet --out BIAS
python3 -m pytest flight_client/test_xray_native.py
# 5b-5e: every adapter joined to the OFF replay R_OFF (run.py check --keep), frames-fed F from it
python3 tools/replay/v1pv2_frames.py gollum/0185_auto --out A_LIN --replay-dir R_OFF --frames-fed F --param DET_V3_REFINE_LINEAR=1
python3 tools/replay/refiner_blur_bias.py gollum/0185_auto --frames A_LIN/0185_auto.parquet --out B_LIN --tone fitted --synthetic-every 0
python3 tools/replay/v1pv2_frames.py gollum/0185_auto --out A_outA --frames-dir .../variants/0185_auto~outA --replay-dir R_OFF --frames-fed F
python3 tools/replay/v3_sweep.py oat gollum/0185_auto --replay-dir R_OFF --frames-fed F --frame-range 1200:1500 --out OAT --jobs 8
python3 -m pytest flight_client/test_v3_tune.py tools/replay/test_containment.py
```

Test status on this branch (each file in its own process): `test_xray_native.py` 8 pass,
`test_frame_driver_native.py` 1, `test_gate_v2_native_defaults.py` 7, `test_gate_localize_filter_v2.py`
30, `tools/replay/test_v1pv2_frames.py` 6, `test_containment.py` 3 (with the two-replay refusal),
`test_v3_tune.py` 2. `test_gate_detector_v2_path.py`
has 1 failure (`test_v2_path_emits_eight_corners_in_body_frame`: the normal comes back None), and
the same test fails identically with the base commit's `gate_detector.py` (2a550ac), so it predates
this work.
