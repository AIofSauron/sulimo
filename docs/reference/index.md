---
description: Quick technical lookup for Sulimo: terminology glossary, coordinate notation, ROS 2 nodes and topics, automated tests, replay verification, and docs contribution guide.
---

# Reference & Testing

Fast-lookup reference material and verification tools for contributors and engineers.

| Page | Contents |
|---|---|
| [Glossary & Coordinate Notation](../glossary.md) | Canonical definitions of frames (`NED`, `FRD`, `AETR`), acronyms (`ESKF`, `OOSM`, `NIS`, `GSC`, `RTMO`, `DCC`, `MSP`), detector modes, and flight phases. |
| [References: Detector Stack](../references.md) | Papers, libraries, pretrained weights and adapted code behind the gate detectors, and where each is used. |
| [ROS 2 Nodes & Topics](nodes.md) | Node inventory, published/subscribed topics, message types (`aigp_msgs`), and launch parameters. |
| [Running the Tests](../testing/running-tests.md) | How to run fast checks, CPU native unit tests, ROS 2 `aigp_core` gtests, and synthetic Gate SLAM. |
| [Regression Testing](../testing/regression.md) | Offline parity testing against golden flight baselines without hardware. |
| [Log Replay & Baseline](../testing/replay.md) | Deterministic replay harness and per-frame detector comparison tools. |
| [Test Inventory (Generated)](../testing/test-inventory.md) | Auto-generated index of all `test_*.py` suites across the repository. |
| [Contributing to the Documentation](../contributing.md) | Building MkDocs locally, regenerating generated pages (`tools/gen_docs.py`), and `pymdownx.snippets` conventions. |
