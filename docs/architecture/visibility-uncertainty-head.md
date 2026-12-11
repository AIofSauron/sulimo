# A visibility / uncertainty head for the main net's corners (design note, 2026-11-10; nothing trained)

**Why.** Estimate item (i): a far gate whose side is hidden behind a nearer gate's post gets a trusted pose 0.7-1.1 m / 17-23° off
(frodo_0200 1402 / 1404). The fix has to make the estimate right by construction, which needs to know which corners are measurements
and how good each one is. Today the net does not tell us that well enough:
- The DCC head's own per-corner spread is only about 2x wider at hidden corners, while their errors are 5-6x the spread.
- On 15.5 k labelled corners from 12 non-test logs (`~/gscrt/est_i/dcc/report.txt`):
  - sigma separates occluded from visible corners at AUC 0.66;
  - the kpt_vis score separates them at AUC 0.46, i.e. no information;
  - occluded corners' sigma is understated 1.1-2.3x;
  - visible corners have heavy tails.
- **Why kpt_vis carries nothing:** the config trains it with `hidden_vis` 0.5 on the three sim sets, and with mmpose's min(1, v) on the
  real set, so a hidden real corner's target is 1.0, the same as a visible one (`train/gate_dataset.py:144-146`). The same
  `keypoints_visible` also weights the coordinate losses.
- **Roll** (`~/gscrt/roll/`): the estimator's level roll is off by about 0.3° (gollum) to 0.7 ± 0.8° (frodo) per flight, and drifts
  about 0.5° within a flight. An upright-prior fit therefore has to carry roll as a parameter with a prior, not as a fixed constraint.

## Literature

- **Heteroscedastic (aleatoric) uncertainty.** Predict a per-output variance and train it with a likelihood (Kendall & Gal, NeurIPS
  2017). The standard way to make a regressor say how sure it is per sample, at the cost of one extra output.
- **Keypoint likelihoods.**
  - Residual Log-likelihood Estimation (Li et al., ICCV 2021) learns a per-keypoint scale with a flow-shaped residual density. It
    gives calibrated sigmas and heavy tails at no inference cost (the flow is train-time only).
  - Bramlage et al. (ICCV 2023) show that pose-regression uncertainties need explicit calibration to be usable downstream.
- **Uncertainty in PnP.**
  - PVNet (Peng et al., CVPR 2019) weights each keypoint in PnP by its predicted covariance (uncertainty-driven PnP). It reported the
    largest gains on occluded objects, which is our case.
  - EPro-PnP (Chen et al., CVPR 2022) treats the pose as a distribution over weighted 2D-3D correspondences.
- **Visibility.** COCO's v = 1 ("labelled, not visible") and YOLO-Pose / RTMO's per-keypoint confidence are trained as visibility
  classifiers. When trained on v, they separate occluded points well. Our target (1.0 for hidden real corners) removes exactly that
  signal.
- **Calibration after training.** Temperature / scale fitting on held-out data (Guo et al., ICML 2017) is the cheap last step: one
  scale per class, fitted on non-test frames.

## Design

**The labels exist.** real_train.json and the sim sets carry v = 2 (visible), v = 1 (occluded, position labelled: tracker-filled on
real, exact on sim) and v = 0 (absent).

**Head changes**, on the pose branch, per anchor and corner, top-K anchors only:
1. **Visibility logit.** BCE against the target 1 for v = 2 and 0 for v = 1; v = 0 ignored. Every set uses the same rule; the real
   set's min(1, v) and the sims' 0.5 are dropped for this output only.
2. **Scale.** log sigma_x and log sigma_y of the DCC expectation's error, trained with a Laplace negative log-likelihood (robust to the
   tracker-filled v = 1 labels), RLE-style (the residual density is train-time only).
   - Applied to v = 2 and v = 1 corners alike, so a hidden corner learns its own wider sigma from its own error.
   - The coordinate losses keep their current weights, so the corner positions are trained as today.
3. **Inference.** 8 x 3 extra numbers per kept anchor. The DCC expectation is unchanged.

**Into the estimate** (C++, NetStage + corners_extract):
- Per corner: sigma_eff² = sigma_net² + p_hidden · s_amodal².
  - s_amodal is the occluded corners' calibrated error scale per range bin, fitted once on non-test frames. It is data, not a tuned
    threshold.
- **The fit.** A sigma-weighted fit of the gate as a vertical plane: yaw, position and a roll offset.
  - The roll offset has a Gaussian prior of 0.8° (the measured per-flight sd), so the estimator's roll bias is absorbed rather than
    rejected.
  - With roll free, 10 of 11 correct far frodo rows already pass chi² (2-10 on 11 dof) using today's sigmas.
- **The test.** chi² at the 99 % point for its degrees of freedom.
  - Pass: range-trusted with the fit's covariance.
  - Fail: bearing only.
  - No pixel bar, no band, no new threshold.
- **The occlusion ring (fix (a), `corners.occlusion_fit`) goes away.** p_hidden comes from the image, not from another instance's
  geometry, so visible inner corners next to a post are no longer thrown out.

## Cheap go / no-go before any full run

**A. Head only, on the frozen deployed trunk** (about 0.5-1 GPU-h). Non-test data only; checkpoint chosen on non-test validation.
Measured on the 12 non-test logs' labelled corners plus bilbo 0044:
- **A1:** visibility AUC (occluded vs visible) ≥ 0.90. Today: 0.66 from sigma, 0.46 from kpt_vis.
- **A2:** robust z of the error over the predicted sigma within 0.8-1.25 for both v = 2 and v = 1, with ≥ 98 % inside 3 sigma.
- **A3:** the weighted upright fit with the roll prior, on non-test labelled far gates (4-20 m):
  - ≥ 95 % of correct gates pass chi²;
  - gates with an occluded corner whose position error is over 3 px get that corner down-weighted (sigma_eff ≥ its error);
  - frodo 1402 / 1404 are diagnostic only (test log): read, not tuned on.

**B. Only if A passes: the whole net, joint run 1's recipe without GSC** (about 2 GPU-h).
- Recipe: unfrozen trunk, KD from the frozen deployed net, its own training mix minus the bar logs.
- Main AP on bilbo 0044 within N = 0.0193 of the teacher.
- A1-A3 again.
- Then the bar with the new fit behind a flag. 0185 once at the end, read-only.

## Cost

- **GPU:** A 0.5-1 h, B about 2 h, the bar and checks about 0.5 h.
- **Orin 25 W:**
  - Net: 24 more output channels on the top-K pose head is under 0.1 ms (the pose head's convs dominate, unchanged).
  - Fit: an 8-point weighted LM with 6 parameters, about 50 µs CPU an instance.
  - The per-frame budget doesn't move.
- **Risks:**
  - v = 1 real labels are tracker-filled, so their noise inflates sigma at hidden corners. The Laplace NLL and the per-class
    calibration absorb it; sim's exact v = 1 labels anchor it.
  - The visibility head may learn "near another gate" rather than "hidden". A3 on clean labelled gates beside other gates checks
    that.

Nothing trains until Neel has seen this.
