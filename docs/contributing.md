# Contributing to the Documentation

This page covers how Sulimo's MkDocs site is built, generated, and maintained. For the full pull-request workflow, code style, and CI gates, see the repository root `CONTRIBUTING.md`.

!!! warning "Zero environment variables"
    No code, script, launch file, YAML file, or documentation page in this repository may read, set, export, or instruct users to pass shell environment variables (`tools/test_no_environment.py`). Always express configuration via ROS 2 node parameters/launch arguments, CLI flags, committed YAML files, or `local.yaml`.

---

## Before a commit

Run the fast integrity gate and strict documentation build from the repository root:

```bash
bash tools/fetch_models.sh
python3 tools/check_fast.py
mkdocs build --strict
```

`tools/check_fast.py` checks course SHA-256 hashes, installed model verification, model manifest/README agreement, `tools/test_no_environment.py`, and `tools/gen_docs.py --check`. GitHub Actions CI (`.github/workflows/ci.yml`) runs these same checks plus CPU unit tests and ROS 2 C++ gtests on every pull request.

---

## Build and Preview Locally

Install MkDocs Material (`pip install -r requirements-docs.txt`, which pins `"mkdocs>=1.6,<2"` for Material compatibility), then run:

```bash
mkdocs serve                 # live preview at http://127.0.0.1:8000 while writing
mkdocs build --strict        # writes site/ (gitignored); ready for disk viewing or GitHub Pages
```

`strict: true` and `omitted_files: warn` are set in `mkdocs.yml`, so any broken link, missing anchor, broken snippet include, or page omitted from `nav:` fails the build.

---

## Generated Pages (Do Not Edit by Hand)

`tools/gen_docs.py` writes three reference pages directly from source files. Never edit them manually—edit the source and regenerate:

| Page | Generated from |
|---|---|
| [params.yaml reference](configuration/params-reference.md) | `flight_client/params.yaml`, `params.py` types, and flight-module reader scan |
| [autonomy.yaml reference](configuration/autonomy-reference.md) | `onboard/autonomy.yaml` and `seqlib.args.build_parser` |
| [Test inventory](testing/test-inventory.md) | All `test_*.py` docstrings and test functions |

```bash
python3 tools/gen_docs.py             # regenerate and commit alongside source edits
python3 tools/gen_docs.py --check     # verify generated pages match source
```

`flight_client/test_docs_generated.py` and `tools/check_fast.py` both run `--check` automatically.

---

## Included Snippets (Single Source of Truth)

Files outside `docs/` (`runs/README.md` and `calibration/<drone>/README.md`) are included at build time via `pymdownx.snippets` so they never drift from their source:

```markdown
--8<-- "calibration/gollum/README.md:8:"
```

Edit those files in place; if you change their opening lines, verify `mkdocs build --strict` so the included line ranges stay aligned.

---

## Where Documentation Goes

| Content | Section |
|---|---|
| Step-by-step hands-on guides for newcomers | `docs/tutorials/` |
| Subsystem design & algorithms | `docs/architecture/` |
| Configuration mechanism & limits | `docs/configuration/` |
| Operational checklists & field procedures | `docs/runbooks/` |
| Per-airframe calibration records | `docs/drones/` |
| Historical engineering decisions | `docs/history/decisions.md` |

Remember to add every new `.md` page to `mkdocs.yml` `nav:` and verify with `mkdocs build --strict`.
