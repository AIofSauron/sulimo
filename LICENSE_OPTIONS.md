# License Decision for Public Release (`cleanup/open-source`)

> **Status:** **DECIDED — `PolyForm-Noncommercial-1.0.0`** added at root [LICENSE](LICENSE) (with vendored attributions in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).  
> **Remaining before public flip:** Confirm the final `Required Notice:` copyright holder line (and whether ONNX weights/datasets stay under the same `LICENSE` or add `CC BY-NC-SA 4.0`).  
> *(Disclaimer: Engineering reference only — not formal legal advice. Check university/lab IP policies if applicable.)*

---

## 1. Team Goals

1. **Open to hobbyists, students, and academic researchers:** Anyone should be able to clone, study, simulate, modify, and share improvements for personal or research use.
2. **No commercial / industry use without explicit permission:** Companies should not be able to take our flight stack for commercial products or internal commercial R&D without negotiating a separate license.
3. **Full freedom for our own private fork:** As the copyright holders, our team keeps unrestricted rights to continue private development, relicensing, or commercialization in a separate private repository.

---

## 2. Comparison of Candidate Licenses

Standard OSI-approved "Open Source" licenses (`MIT`, `Apache-2.0`, `GPLv3`, `AGPLv3`) are forbidden from restricting commercial fields of endeavor. Preventing industry use therefore requires a **non-commercial source-available** license (or accepting strong copyleft as a softer deterrent).

| License | Category | Blocks Internal Industry R&D? | Blocks Commercial Products? | Allows Hobbyists & Academia? | CUDA / TensorRT Compatibility | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`PolyForm-Noncommercial-1.0.0`** *(Current Lean)* | Source-available (non-commercial) | **Yes** | **Yes** | **Yes** | **Clean** | Purpose-built for source code; official SPDX ID; short, clear, dual-licensing friendly. |
| **`CC BY-NC-SA 4.0`** *(Weights / Data / Docs only)* | Creative Commons (non-commercial) | **Yes** | **Yes** | **Yes** (share-alike) | N/A | Good companion for ONNX weights, probe clips, maps, and docs. **Not recommended for source code** (Creative Commons advises against CC on software). |
| **`GPLv3` / `AGPLv3`** | True OSI Open Source (strong copyleft) | **No** *(internal use without distribution is allowed)* | **Soft deterrent** *(must open-source distributed derivatives)* | **Yes** | **Friction** *(proprietary CUDA/TensorRT linking requires an explicit exception)* | Strong deterrent against commercial shipping, but does not prevent companies from flying/studying it internally. |
| **`MIT` / `Apache-2.0`** | True OSI Open Source (permissive) | **No** | **No** | **Yes** | **Clean** | Does not meet our non-commercial requirement; listed for baseline comparison only. |

---

## 3. Why `PolyForm-Noncommercial-1.0.0` Fits Best

1. **Designed specifically for software:** Unlike Creative Commons licenses, `PolyForm-Noncommercial-1.0.0` was drafted by software licensing attorneys with explicit source/binary, modification, patent-adjacent clarity, and noncommercial scope definitions (`SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0`).
2. **Closes the internal-R&D loophole:** Under `GPLv3` (and even `AGPLv3` for offline embedded software), a company can legally clone a drone stack and run it internally for R&D forever without distributing a single byte. `PolyForm-Noncommercial-1.0.0` prohibits commercial use outright unless a commercial license is granted by the copyright holders.
3. **Public drone-race & organization scope (key nuances):**
   - **For-profit company entering a public drone race:** **Prohibited** — competing under a company banner (for prize money, marketing/PR, recruiting, or R&D benchmarking) is commercial even if the code is not sold as a product.
   - **Independent hobbyists / company employees strictly on personal time:** Permitted under *Personal Uses* (*"hobby projects"* / *"amateur pursuits"* **without any anticipated commercial application**), with zero company sponsorship or commercial tie-in. *(Cash-prize competitions are a gray area for independent teams; conservative corporate legal teams avoid it.)*
   - **Universities, public research labs, & government institutions:** Explicitly permitted under *Noncommercial Organizations* regardless of funding source.
4. **Dual-licensing ready:** Retains a clean path for our team to grant commercial licenses later if ever desired, while keeping hobbyist/academic use completely free.
5. **Accurate public positioning:** On the public `README.md`, describe the repo as **"public / source-available for non-commercial, hobbyist, and academic use"** (avoiding the narrow OSI "open source" label so there is no licensing-terminology confusion).

---

## 4. Third-Party Dependency Compatibility Audit

Verified against `final-2026-12-10` (`424d2844`):

| Dependency | Location / Coupling | License | Compatible with `PolyForm-Noncommercial-1.0.0`? | Action Required |
| :--- | :--- | :--- | :---: | :--- |
| **`pybind11`** | Vendored in `native/third_party/pybind11/` | BSD-3-Clause | **Yes** | Keep `native/third_party/pybind11/LICENSE` intact. |
| **`Eigen 3.4.0`** | Vendored in `native/third_party/eigen/` | MPL-2.0 | **Yes** | File-level copyleft only; keep unmodified with its license notices in `native/third_party/eigen/`. |
| **ROS 2 Humble** | System packages (`rclcpp`, `rclpy`, etc.) | Apache-2.0 | **Yes** | Standard dynamic/build dependency. |
| **Gazebo Harmonic** | System packages (`gz-transport13`, etc.) | Apache-2.0 | **Yes** | Standard dynamic/build dependency. |
| **Betaflight 4.4.3 SITL** | Not vendored (cloned externally by `build_sitl.sh`; UDP/MSP boundary) | GPLv3 | **Yes** | Clean process/socket boundary; never vendor Betaflight source into the repo. |
| **NVIDIA CUDA / TensorRT** | System SDK linked at build time | NVIDIA EULA | **Yes** | Avoids GPLv3 proprietary-library linking friction. |

---

## 5. Sign-Off Checklist Before Adding `LICENSE`

- [ ] **Contributor consent:** Confirm all code/weight contributors agree to the final license choice (`PolyForm-Noncommercial-1.0.0` + optional `CC BY-NC-SA 4.0` for weights/datasets).
- [ ] **Copyright holder line:** Decide the exact copyright notice (e.g., team name, lab/institution name, or named contributors).
- [ ] **University / lab IP check:** Verify whether any funded/academic work requires institutional sign-off or specific notice wording.
- [ ] **Model weights & datasets:** Confirm whether ONNX weights (`ml_detector_models/`) and probe clips use the same `PolyForm-Noncommercial-1.0.0` license or a separate `CC BY-NC-SA 4.0` notice.
- [x] **Add `LICENSE` file** (verbatim SPDX `PolyForm-Noncommercial-1.0.0`) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) summarizing vendored `pybind11 2.13.6` and `Eigen 3.4.0`.
