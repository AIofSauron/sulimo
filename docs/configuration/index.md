---
description: Configuration layers, standard tuning knobs, SE(3) control limits, and auto-generated parameter references for Sulimo.
---

# Configuration & Tuning

Sulimo enforces a **zero-environment-variable** design: every runtime setting resolves deterministically from committed YAML files, CLI flags, ROS 2 launch arguments, and gitignored `local.yaml`.

## Standard Configuration

Start here to understand where parameters live and which knobs are routinely adjusted:

| Page | Purpose |
|---|---|
| [Configuration Layers](layers.md) | Precedence order across code defaults, `autonomy.yaml`, profiles, planned run files, and CLI overrides (`bundle.json`). |
| [Parameters (`params.yaml`)](params.md) | How the single-YAML parameter registry works with zero environment variables. |
| [What to Turn (Tuning Guide)](tuning.md) | Practical map of trajectory, SE(3) tracker, FC, and detector knobs with simulator reference values. |

## Advanced Limits & Generated Reference

For exact bounds, safety guards, and complete auto-generated parameter inventories (verified in CI by `tools/gen_docs.py --check`):

| Page | Purpose |
|---|---|
| [Limits on the SE(3) Course Law](se3-limits.md) | Offline trajectory planner bounds, in-flight tracker caps/leads, and sequencer safety guards with their empirical basis. |
| [`params.yaml` Reference (Generated)](params-reference.md) | Complete auto-generated catalog of `flight_client/params.yaml` keys, types, defaults, and readers. |
| [`autonomy.yaml` Reference (Generated)](autonomy-reference.md) | Complete auto-generated catalog of `onboard/autonomy.yaml` and `seqlib/args.py` flight/drone options. |
