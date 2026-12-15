---
description: References for Sulimo's gate detector stack (learned main net, GSC out-of-frame net, classical V3 / V1pV2): the papers we followed, the code we adapted, and the pretrained weights and data the models start from.
---

# References: Gate Detector Stack

The papers the gate detectors were built from, the code that was adapted from other projects, and the pretrained weights and data behind the shipped models. Licenses for adapted code and weights are in [`THIRD_PARTY_NOTICES.md`](https://github.com/AIofSauron/sulimo/blob/main/THIRD_PARTY_NOTICES.md). The estimator's references are in [State Estimation Math §9](architecture/estimation-math.md#9-references).

## Learned main net (`ml`, `ml_gsc`)

| # | Reference | Used for |
|---|---|---|
| 1 | P. Lu, T. Jiang, Y. Li, X. Li, K. Chen, W. Yang. **RTMO: Towards High-Performance One-Stage Real-Time Multi-Person Pose Estimation.** CVPR 2024. [arXiv:2312.07526](https://arxiv.org/abs/2312.07526) | The main net's architecture (RTMO-t) and DCC head; its head was warm-started from 8 of the body7 keypoints |
| 2 | MMPose Contributors. **OpenMMLab Pose Estimation Toolbox and Benchmark.** 2020. <https://github.com/open-mmlab/mmpose> | Training; the CPU DCC (`native/gate_net/dcc_cpu.*`, `tools/dcc_cpu.py`) is ported from its `rtmo_head.py` |
| 3 | MMDeploy Contributors. **OpenMMLab's Model Deployment Toolbox.** 2021. <https://github.com/open-mmlab/mmdeploy> | ONNX export (`RewriterContext`, deploy configs adapted from `configs/mmpose/`) |
| 4 | M. B. Azhari, D. Han, J. I. You, S. Park, D. H. Shim. **Drift-Corrected Monocular VIO and Perception-Aware Planning for Autonomous Drone Racing.** 2025. [arXiv:2512.20475](https://arxiv.org/abs/2512.20475) | Corner label convention and augmentation recipe |
| 5 | A. Buslaev, V. I. Iglovikov, E. Khvedchenya, A. Parinov, M. Druzhinin, A. A. Kalinin. **Albumentations: Fast and Flexible Image Augmentations.** Information 11(2):125, 2020 | Motion and Gaussian blur augmentation |
| 6 | Ultralytics. **YOLOv5** v6.0, 2021. <https://github.com/ultralytics/yolov5> | Focus layer rewritten as a 6×6 stride-2 conv (the shipped "L0" net) |
| 7 | M. B. Azhari, D. Han, S. J. Park, D. H. Shim. **Robust Tightly-Coupled Filter-Based Monocular Visual-Inertial State Estimation and Graph-Based Evaluation for Autonomous Drone Racing.** 2026. [arXiv:2603.02742](https://arxiv.org/abs/2603.02742) | Gate corner specification (four inner corners, ordering) |

## GSC out-of-frame net

GSC (gate-surface coordinates) predicts, per image cell, where on the gate that cell lies, then recovers the gate pose by robust PnP. Its design applies the dense-correspondence 6D pose family to gates.

| # | Reference | Used for |
|---|---|---|
| 8 | T. Hodaň, D. Baráth, J. Matas. **EPOS: Estimating 6D Pose of Objects with Symmetries.** CVPR 2020; G. Wang, F. Manhardt, F. Tombari, X. Ji. **GDR-Net.** CVPR 2021; K. Park, T. Patten, M. Vincze. **Pix2Pose.** ICCV 2019 | Dense surface coordinates followed by PnP |
| 9 | B. Cheng et al. **Panoptic-DeepLab.** CVPR 2020 | Per-cell centre votes to group cells into gates |
| 10 | M. Seitzer, A. Tavakoli, D. Antic, G. Martius. **On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks** (β-NLL). ICLR 2022 | Uncertainty loss |
| 11 | S. K. Esser, J. L. McKinstry, D. Bablani, R. Appuswamy, D. S. Modha. **Learned Step Size Quantization.** ICLR 2020. [arXiv:1902.08153](https://arxiv.org/abs/1902.08153) | INT8 quantization-aware training |
| 12 | T. Collins, A. Bartoli. **Infinitesimal Plane-Based Pose Estimation** (IPPE). IJCV 109(3):252–286, 2014. [doi:10.1007/s11263-014-0725-5](https://doi.org/10.1007/s11263-014-0725-5) | Planar pose solve (GSC and the classical detectors) |
| 13 | P. H. S. Torr, A. Zisserman. **MLESAC: A New Robust Estimator with Application to Estimating Image Geometry.** CVIU 78(1):138–156, 2000 | MSAC support score in the GSC solver |
| 14 | D. Nistér. **Preemptive RANSAC for Live Structure and Motion Estimation.** ICCV 2003 | Preemptive hypothesis scoring in the GPU solver |

## Pretrained weights and data

| Weights | Source | Used as |
|---|---|---|
| RTMO-t body7 (`rtmo-t_8xb32-600e_body7-416x416-f48f75cb_20231219.pth`) | [MMPose model zoo](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmo) | Starting weights of the main net |
| YOLOX-tiny COCO (`yolox_tiny_8x8_300e_coco_20211124_171234-b4047906.pth`) | [MMDetection model zoo](https://github.com/open-mmlab/mmdetection/tree/main/configs/yolox) | Starting weights of the GSC trunk (CSPDarknet) |

These checkpoints were trained by OpenMMLab on COCO (T.-Y. Lin et al., ECCV 2014) and the body7 pose mix (COCO, AI Challenger, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18). The model zoo states no separate license for the weights; MPII's terms are non-commercial.

Training renders use [Poly Haven](https://polyhaven.com) CC0 HDRIs and textures. Real-footage corner labels were made with CoTracker3 (N. Karaev et al., ICCV 2025, [arXiv:2410.11831](https://arxiv.org/abs/2410.11831); CC BY-NC 4.0). Camera constants and gate dimensions come from the AI Grand Prix development kit (`PyAIPilotExample`) and competition specification.

## Classical detectors (V3, V1pV2)

| # | Reference | Used for |
|---|---|---|
| 15 | [OpenCV](https://opencv.org) | Masks, contours and `solvePnP`; `native/detector_v2/corners_pose_fast.*` transcribes its IPPE solver and `CvLevMarq` |
| 16 | C. De Wagter, F. Paredes-Vallés, N. Sheth, G. de Croon. **The Sensing, State-Estimation, and Control Behind the Winning Entry to the 2019 Artificial Intelligence Robotic Racing Competition.** Field Robotics 2:1263–1290, 2022. [doi:10.55417/fr.2022042](https://doi.org/10.55417/fr.2022042) | The gate-prior idea behind `DET_PRIOR` (`gate_prior.py`) |
| 17 | G. Borgefors. **Distance Transformations in Digital Images.** CVGIP 34(3):344–371, 1986 | Chamfer distance transform in `DET_PRIOR` |
| 18 | R. Hartley, A. Zisserman. **Multiple View Geometry in Computer Vision**, 2nd ed., 2004 (Ch. 5); A. Vakhitov, L. Ferraz, A. Agudo, F. Moreno-Noguer. **Uncertainty-Aware Camera Pose Estimation from Points and Lines.** CVPR 2021 | Pose covariance on each sighting (`pose_uncertainty.py`) |
