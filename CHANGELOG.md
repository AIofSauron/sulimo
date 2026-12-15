# Changelog

All notable changes to **Sulimo** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Structured GitHub issue forms (`.github/ISSUE_TEMPLATE/`) and pull request template (`.github/PULL_REQUEST_TEMPLATE.md`).
- `requirements.txt` and `requirements-docs.txt` to keep local installs, documentation builds, and CI dependencies aligned.
- `CHANGELOG.md` for in-repository release tracking.
- `docs/references.md`: citations for the gate detector stack (papers followed, adapted code, pretrained weights); README Acknowledgements section; `references` in `CITATION.cff`; MMPose (adapted code) and pretrained weights in `THIRD_PARTY_NOTICES.md`; source comments in the detector code.

### Changed
- Aligned ROS 2 package manifests (`aigp_core`, `aigp_msgs`, `aigp_nodes`) to version `1.0.0`, license `PolyForm-Noncommercial-1.0.0`, Team AI of Sauron organization maintainer metadata, and repository URLs.
- Replaced placeholder maintainer contact in `CODE_OF_CONDUCT.md` with GitHub Private Vulnerability Reporting and maintainer contact links.
- Pinned `"mkdocs>=1.6,<2"` consistently across `README.md`, `docs/getting-started/setup.md`, `docs/contributing.md`, and `requirements-docs.txt`.
- Hardened `.github/workflows/ci.yml` with explicit least-privilege `permissions`, workflow concurrency cancellation, non-root Python setup in `python-tests`, and ROS 2 `aigp_nodes` package/binary install verification.
- Converted remaining internal `TODO` banners in published architecture and testing docs into structured open-notes / documentation-roadmap callouts.

## [1.0.0] - 2026-12-12

### Added
- Initial public release of the **Sulimo** autonomous drone racing stack frozen from the 2026 AI Grand Prix Finals (5th place overall, 23.92 s two-lap race, 11.90 s/lap on `gandalf`).
- Deterministic ROS 2 Humble C++17 flight graph (`ros2_ws/src/aigp_msgs`, `aigp_core`, `aigp_nodes`) with localhost-only Fast DDS isolation and mandatory props-off dry-run default (`fly:=false`).
- Perception stack: TensorRT FP16 gate-corner network + INT8 QAT out-of-frame Gate Segment Classifier (`ml_gsc`) and zero-GPU classical C++ detector (`v3`), with SHA-256-verified ONNX models under `ml_detector_models/`.
- 15-state Error-State Kalman Filter (`native/eskf/`) with view-correlated gate-map fusion and out-of-sequence measurement (OOSM) rewind.
- Minimum-snap trajectory generator (`tools/traj/`) and SE(3) + tilt-prioritized SO(3) geometric rate controller (`native/control/`) into Betaflight 4.4.3 `RATE` mode over MSP override.
- Hand-carried monocular Gate SLAM (`tools/slam/`) and SHA-256-verified course packages (`courses/`).
- Closed-loop Gazebo Harmonic + Betaflight 4.4.3 Lockstep SITL simulation (`sim/`, `tools/betaflight/`) with automated gate, tracking, timing, and safety scorers.
- MkDocs Material documentation site ([aiofsauron.github.io/sulimo](https://aiofsauron.github.io/sulimo/)) with 7 tutorials, architecture references, calibration records, and field runbooks.
- Public release video/clip assets (`day_one_0200.camera.mkv`, `probe_clip.mkv`, `timing_*.mkv`, and `race15_sim_vs_real_balcony_1x_audio.mp4`) attached to GitHub Release `v1.0.0`.
