# V3 exposure normalisation (`DET_V3_EXPOSURE_NORM`)

Track C: make the classical detector (V3, the per-blob merge over V1pV2) hold up under motion blur at racing speed and
under the brighter, uneven light of an indoor venue. This note says where V3 lost gates, what was built, and what it
measured. Environment: WSL Ubuntu-22.04, python3 3.10, numpy 1.21.5, OpenCV 4.5.4, the laptop's build of
`native/detector_v2`, 2026-10-19.

"Accurate" everywhere below: a frame whose localisation error is within max(5 % of range, 0.3 m) (the location-gain
rule, `train/location_gain.py`), scored against the honest 0185 labels (414 frames with a reference per set) or, for
the sim sets, the renderer's truth.

## 1. Where V3 loses gates (the diagnosis)

`tools/replay/v3_exposure_stages.py` puts every labelled gate of a set into one stage (accurate, inaccurate fit,
unpublished and why, bearing-only, no corners, no candidate) and measures the ring's pixels in the red mask.

* **Motion blur is not the cause.** On the blur-only 0185 set V3 goes from 351 accurate frames (2 ms, 1 px streak) to
  328 (4 ms, 20 px streak). On the sim racing line the classical detector is flat from 1x to 20x speed (table in
  section 3). A blur-robust corner refiner was therefore not built.
* **Brightness is.** Every colour threshold of the cascade is absolute in 8-bit units (the red mask's
  R - max(G, B) >= 30 and R >= 45, the segmenter's hysteresis, the refiners' minimum contrast). In a brighter frame
  the carpet's and walls' reddish tint crosses the margin, the mask leaks into the floor, and the fits come out too
  large or not at all. The losses at 10 and 16 ms concentrate on frames with almost no streak; they follow the light.
* **Washed-out rings cannot be recovered by colour.** Under the spotlights and mixed presets at 10-16 ms the rings
  clip to white or yellow: 0-10 % of ring pixels pass the red seed test, 100 % are clipped. No threshold finds a red
  ring that is not red in the picture; a clipped-yellow rule finds 40-60 % of those rings but also 1-10 % of the
  background, and was not pursued.

## 2. What was built

Before every stage of the V1pV2 frame, the picture is divided by max(1, L / 80), where L is a smoothed brightness map
(max of B, G, R; Gaussian, sigma 60 px at 960 wide, computed at 1/8 scale). Bright regions are scaled down to a
brightness of 80, dark ones are left alone, nothing is ever brightened. The whole frame is left untouched unless the
map's peak is above 185 (`DET_V3_EXPOSURE_NORM_ABOVE`). 0185's brightest frame peaks at 175, so the flown run's
pixels never change. Since 2026-10-22 a frame whose MEAN brightness is 128 or more is not scaled either
(`DET_V3_EXPOSURE_NORM_BELOW`, section 6).

| parameter | V3 | default (V1pV2) |
|---|---|---|
| `DET_V3_EXPOSURE_NORM` | on | off |
| `DET_V3_EXPOSURE_NORM_MODE` | local | local |
| `DET_V3_EXPOSURE_NORM_REF` | 80 | 80 |
| `DET_V3_EXPOSURE_NORM_SIGMA_PX` | 60 | 60 |
| `DET_V3_EXPOSURE_NORM_ABOVE` | 185 | 0 |
| `DET_V3_EXPOSURE_NORM_BELOW` | 128 (since 2026-10-22, section 6) | 0 |
| `DET_V3_EXPOSURE_NORM_BELOW` | 128 (since 2026-10-22, section 6) | 0 |

* C++: `native/detector_v2/exposure_norm.{hpp,cpp}`, applied at the top of `FrameDriver::frame` (the ROS node) and
  bound as `_gate_v2_native.exposure_normalise`, which the worker's `GateDetector._expo` calls (once per frame,
  memoised) before `detect()` and `observe_all()`. The Python reference `gate_detector.exposure_normalise` is held to
  the C++ byte for byte by `flight_client/test_exposure_norm.py`.
* A `global` mode (one gain per frame from the mean brightness) is kept for comparison; it gives less (section 4).

## 3. Results

Accurate frames, the 0185 indoor exposure variants (four lighting presets, 1656 labelled frames per exposure),
the real implementation (V3 with the arm, run through `v1pv2_frames.py`):

| exposure | V1pV2 | V3 before | V3 now | gained / lost vs V3 before | learned net |
|---|---|---|---|---|---|
| 0.1 ms | 787 | 1040 | 1268 | +248 / -20 | 1252 |
| 0.5 ms | 930 | 948 | 1257 | +331 / -22 | 1175 |
| 2 ms | 842 | 858 | 1181 | +340 / -17 | 1107 |
| 4 ms | 765 | 785 | 1101 | +354 / -38 | 1076 |
| 10 ms | 541 | 572 | 735 | +228 / -65 | 1141 |
| 16 ms | 375 | 389 | 622 | +302 / -69 | 1032 |

Per preset, at 10 / 16 ms: dim 225 -> 275 / 142 -> 319 (net 295 / 226), flicker 266 -> 340 / 230 -> 297
(net 315 / 296), spotlights 11 -> 13 / 0 -> 0 (net 268 / 230), mixed 70 -> 107 / 17 -> 6 (net 263 / 280). The
gap to the net that remains at 10-16 ms is the spotlights and mixed presets, where the rings are clipped (section 1).

The real flight, 0185, 2 ms:

* Full run, every frame, the same replay join: V3 with the arm publishes exactly what V3 publishes (68622 rows,
  identical apart from timings), so containment against V1pV2 is V3's own (131 violations, 0 new; the known
  consolidation at frame 1856 is among them).
* The blur-quality re-encode of 0185 at 2 ms (`e2_k1`): 353 accurate frames against V3's 351 and V1pV2's 345;
  against V1pV2, 9 new and 1 lost (V3: 7 / 1).

The sim racing line (0185's path, Blender, 206 frames with truth per set):

| set | V1pV2 | V3 before | V3 now | gained / lost | learned net |
|---|---|---|---|---|---|
| 1x speed, 2 ms | 163 | 165 | 169 | +4 / -0 | 192 |
| 4x speed, 2 ms | 163 | 165 | 168 | +3 / -0 | 193 |
| 10x speed, 2 ms | 168 | 169 | 171 | +2 / -0 | 191 |
| 10x speed, 4 ms | 164 | 166 | 170 | +4 / -0 | 194 |
| 20x speed, 2 ms | 163 | 164 | 166 | +2 / -0 | 193 |

Cost on the laptop, one process, single-threaded: the normaliser itself 1.1 ms a frame when it does not act (the
brightness map) and 3.1 ms when it does. The whole frame's median, V3 before / V3 now: 31.6 / 31.7 ms on a 0185-like
frame (ex2_flicker), 52.9 / 51.4 ms on ex10_dim, 91.9 / 91.6 ms on ex2_spotlights (a scaled frame has fewer bright
blobs, which pays for the scaling). V1pV2 on the 0185-like frame is 24.7 ms here against 28.7 ms on the Orin, a ratio
of 1.16: arithmetic, not measured on the board, puts V3 now at ~37 ms median on the Orin on 0185-like frames.

## 4. Variants measured and not chosen

Through an experiment wrapper over the same adapter (accurate frames at 0.1 / 0.5 / 2 / 4 / 10 / 16 ms):

| variant | totals | why not |
|---|---|---|
| global, ref 80, always on | 1156 / 1204 / 1081 / 1082 / 742 / 561 | touches 278 of 0185's frames: 153 new containment violations on 0185 (147 reprojection +0.01 px median, 5 lost fixes) |
| global, ref 80, only above 96 | 1153 / 1196 / 1075 / 1078 / 722 / 557 | 0185 untouched, but less than local everywhere |
| local, ref 80, always on | 1273 / 1278 / 1194 / 1119 / 786 / 625 | 0185's lamps peak at 117 (median frame): 8 lost fixes on 0185 at 2 ms |
| local, ref 90 | 1225 / 1251 / 1128 / 1065 / 769 / 594 | less |
| global plus dark-frame gain (x3 max) | 1186 / 1200 / 1082 / 1082 / 742 / 561 | more losses at 0.1 ms (-70) for +30 |

## 5. Not done

* No blur-robust corner refiner: blur is not where the frames are lost (section 1).
* Clipped rings (spotlights, mixed at 10-16 ms) are not recovered by the scaling; that needs a shorter exposure, the
  learned net, or the warm fallback of section 7 (off).
* Not run on the Orin: the runtime there is the laptop's ratio, not a measurement. The CUDA dense stage does not
  cover the normaliser (it runs on the CPU before it).
* The trigger (185) is set from one flight's brightest frame; a venue brighter than 0185 everywhere is what it acts
  on, and that has not flown.
* `runs/candidates/learned*.yaml` copy V3's arms by hand and were not given this one.
* The sim sets were rendered by another agent's sweep (`~/sgap/sets`); only the detector runs and scoring are mine.

## 6. The brightness ceiling (`DET_V3_EXPOSURE_NORM_BELOW`, 2026-10-22)

Scored with wrong frames as well as accurate ones (`sim_lg.py real`, best pairing: a frame is **wrong** when its fix
is outside max(5 % of range, 0.3 m) or a range-trusted published row overlaps no labelled gate), the scaling of
section 2 raised the wrong frames at 4 ms (351 -> 396) and 10 ms (377 -> 438), and on 8 of the 24 variants:
spotlights at 0.5 / 2 / 4 / 10 / 16 ms (+37 / +24 / +82 / +46 / +20), mixed at 10 / 16 ms (+44 / +37), flicker at
4 ms (+1). Baseline here is V3 with the arm off, run from the same tree.

* **What the new wrong frames are.** 838 frames over the 24 variants: 669 an inaccurate fix, 143 a stray sighting
  (range-trusted, on no labelled gate; some of them are real gates the honest labels leave out), 26 both. 574 of the
  inaccurate ones are frames where V3 had no fix at all. The offending rows are mostly v2 fits (outer, mixed, inner)
  and the classical `hsv+solvepnp`; looked at (360p stills), they are quads whose corners sit on the lit carpet or
  span half the frame, and fits to rings whose clipped half the scaling cannot bring back.
* **No single stage is the cause.** An experiment wrapper handed the scaled frame to all stages but one (v2's
  detect, the verdict, the classical strong mask, the classical observe/partial/merge image): every one of the four
  still raised wrong frames on 7-9 variants, and each removal cost accurate frames. The rise follows the frame, not
  the stage.
* **It follows how bright the whole frame is.** Per labelled frame, the frames the scaling made newly wrong have a
  higher mean brightness (median 185 against 155 for the newly accurate ones) and more clipped white (20 % against
  9 %). Choosing, frame by frame, V3 with the arm or without by mean brightness, every ceiling from 112 to 136 left no
  variant with more wrong frames; 140 and up did not.

So the arm now also requires the frame's mean brightness (`frame_brightness`: max(B, G, R) over every 4th row and
column, the global mode's statistic) to be under 128, the middle of that range: a frame bright all over is left as it
is. C++: `ExposureNormConfig::below`, checked in `exposure_normalise` before either mode (the Python reference does
the same; `test_exposure_norm.py` holds them equal with the ceiling). 0185 is untouched as before (its frames never
pass 185).

Accurate frames / wrong frames, the 24 indoor variants (414 labelled frames each), the real implementation:

| exposure | V3, arm off | V3 at 10f4993 | V3 now (ceiling 128) |
|---|---|---|---|
| 0.1 ms | 1053 / 331 | 1272 / 298 | 1162 / 309 |
| 0.5 ms | 961 / 368 | 1262 / 348 | 1060 / 310 |
| 2 ms | 874 / 348 | 1190 / 330 | 1020 / 308 |
| 4 ms | 801 / 351 | 1119 / 396 | 811 / 345 |
| 10 ms | 593 / 377 | 744 / 438 | 641 / 363 |
| 16 ms | 399 / 343 | 625 / 354 | 507 / 317 |

Against the arm off, no variant has more wrong frames (the largest drop: ex0.5_mixed -58), and accurate frames rise at
every exposure; spotlights at 0.5-16 ms, mixed at 10-16 ms and flicker at 10-16 ms are now exactly V3 with the arm
off. The price is accurate frames: about two thirds of 10f4993's gain is given back, most of it on spotlights and
mixed at 0.5-4 ms, where those frames came with more wrong ones than right. Ceiling 132 measured the same per-variant
pass (+28 accurate frames in all); 128 was kept for margin.

The real flight, 0185, full run at 2 ms: the published parquet is byte-identical to 10f4993's (68622 rows),
containment against V1pV2 131 violations as before. The sim racing line (six sets): accurate and wrong frames equal
to the arm off and to 10f4993 on every set.

## 7. The warm fallback (`DET_V3_WARM_FALLBACK`, off, 2026-10-22)

Section 5 left the clipped rings: under spotlights or at 10-16 ms the red ring clips to yellow or orange (R at 255, G
well above B), the red mask finds none of it, and the scaling of section 2 cannot bring it back (it is off on those
frames anyway, section 6). The fallback recolours such a frame and runs V1pV2 on it a second time:

* **The frame.** Only when the smoothed brightness map (section 2's local map) peaks above `DET_V3_WARM_ABOVE` (185,
  over 0185's brightest frame: 0185 is never touched). Every pixel with R >= 250, G >= 150 and G - B >= 80
  (`DET_V3_WARM_R_MIN` / `_G_MIN` / `_GB_MIN`) gets G := B, so R - max(G, B) is large again and the ring reads red;
  white print and white walls (R = G = B) stay white. C++ `warm_recolour` (exposure_norm.cpp), Python reference
  `gate_detector.warm_recolour`; `test_exposure_norm.py` holds them equal.
* **The second detector.** The recoloured frame goes through a detector of its own (Python: `make_net_publisher`, its
  own v2 memo and localize-filter tracks; C++: a second `FrameDriver`), on every frame that triggers.
* **What it may publish.** Its range-trusted rows replace the frame's list only when that list has no range-trusted
  row; and never its fits to the ring's outer edge, `hsv+solvepnp` and `v2+pnp+trusted+outer`
  (`WARM_OUTER_METHODS`): the bloom round a clipped ring is warm-clipped too, turns red with it, and moves the outer
  edge outward.

Why the outer fits are left out. With every range-trusted row taken, the fallback added 151 accurate frames at
10-16 ms but raised the wrong frames on 10 of the 24 variants (ex10_mixed +13, ex16_mixed +18, ex10_spotlights +14,
...). Of the 112 offending rows on the new wrong frames, 95 were classical full-quad fits (`hsv+solvepnp`: 52 fixes
0.5-3 m off on frames where V3 had none, 43 stray rows on lamps), 10 v2 outer fits, 5 v2 inner, 1 classical inner.
Without `hsv+solvepnp` three variants still rose by one frame each, two of them on a v2 outer fit 7-8 % long or
short; without both, one.

Two other rules were measured and dropped: replacing only a frame with no row at all, or only rows that overlap none
of the frame's own, each removed every rise and nearly every gain (+2 accurate frames in all): the frames the fallback
helps are ones where V3 saw the gate but did not trust its range. Gating on the frame's mean brightness (only frames
section 6 leaves alone, 128 and up) changed nothing: almost every frame of these variants passes both triggers.

Accurate frames / wrong frames, the 24 indoor variants (414 labelled frames each), `sim_lg.py real`, best pairing:

| exposure | V3, arm off | V3 (ceiling 128) | V3 + warm, all rows | V3 + warm (committed) |
|---|---|---|---|---|
| 0.1 ms | 1053 / 331 | 1162 / 309 | 1161 / 312 | 1161 / 310 |
| 0.5 ms | 961 / 368 | 1060 / 310 | 1060 / 313 | 1060 / 310 |
| 2 ms | 874 / 348 | 1020 / 308 | 1020 / 311 | 1020 / 308 |
| 4 ms | 801 / 351 | 811 / 345 | 811 / 344 | 810 / 336 |
| 10 ms | 593 / 377 | 641 / 363 | 712 / 391 | 665 / 350 |
| 16 ms | 399 / 343 | 507 / 317 | 582 / 345 | 530 / 307 |

Against V3: +48 accurate frames at 10-16 ms (ex16_mixed +18, ex10_spotlights and ex10_mixed most of the rest) and
32 fewer wrong frames at 4-16 ms, but one variant has one more wrong frame (ex0.1_spotlights frame 4842: V3's
untrusted v2 inner sighting, 0.39 m off, replaced by the recoloured frame's trusted one, 1.9 m off) and the
accurate frames fall by one at 0.1 ms and at 4 ms. That misses the bar (no variant may gain a wrong frame), so the arm
is **off** and not in the V3 preset. The real flight, 0185, full run at 2 ms: byte-identical to V3 with the arm off
and on (no frame of 0185 passes 185); containment against V1pV2 131 violations as before. The sim racing line (six
sets): accurate and wrong frames equal to V3 on every set.
