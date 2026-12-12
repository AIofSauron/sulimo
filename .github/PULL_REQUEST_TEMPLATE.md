## Summary

<!-- Concise summary of what this PR changes and why. -->

## Related Issues

<!-- Link issues with `Closes #123` or `Refs #123`, if applicable. -->

## Verification

<!-- Describe the tests, builds, or simulation runs executed to verify this change. -->

- [ ] `bash tools/fetch_models.sh && python3 tools/check_fast.py`
- [ ] `mkdocs build --strict`
- [ ] `bash native/build.sh --cuda 0 all` + `python3 tools/scenario.py scenarios/unit_tests.yaml`
- [ ] ROS 2 CPU build & `aigp_core` gtests (if `ros2_ws/` or `native/` changed)
- [ ] Gazebo + Betaflight SITL or hardware verification (if flight behavior changed)

## Repository Invariants Checklist

- [ ] **Zero environment variables:** No code, script, Dockerfile, YAML, or documentation introduces shell environment variables (`tools/test_no_environment.py`).
- [ ] **Generated docs synchronized:** If parameters, CLI args, or test files changed, regenerated with `python3 tools/gen_docs.py`.
- [ ] **Course & model integrity:** All course/model manifests and SHA-256 checksums remain valid (`tools/check_fast.py`).
- [ ] **Flight safety preserved:** Props-off dry-run default (`fly:=false` in `drone.launch.py`) and YAML `fly`/`dry_run` restrictions are intact.
- [ ] **Secrets hygiene:** No ELRS bind phrases, SSH keys/fingerprints, Wi-Fi PSKs, `mcu_id` serials, or personal filesystem paths are included.
- [ ] **Licensing:** Contributions are submitted under the repository's license (`LICENSE`).
