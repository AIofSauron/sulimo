"""The recommended models are named the same everywhere: the newest manifest (tools/models_manifests/), the README's Models table,
docs/runbooks/get-the-models.md, the ml_gsc run config's DET_NET_ENGINE, the preflight's engine check and the drone launch's build command.
Only the recommended model files sit at models/learned/ top level in the manifest (Neel 2026-11-23: everything else is obsolete).
Run: python3 tools/test_models_readme.py"""
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "onboard"))
from seqlib import launch_record as lr          # noqa: E402


def _read(rel):
    with open(os.path.join(REPO, rel), encoding="utf-8") as f:
        return f.read()


def _manifest():
    name, path = lr.newest_manifest(REPO)
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            t = line.split()
            if len(t) >= 4 and not line.lstrip().startswith("#"):
                rows.append(dict(sha=t[0], size=int(t[1]), asset=t[2], dest=t[3], optional=len(t) > 4 and t[4] == "optional"))
    return name, rows


def _models(rows):
    """{role: row} of the manifest's model graphs (the .onnx files under models/learned/)"""
    onnx = [r for r in rows if r["dest"].startswith("models/learned/") and r["dest"].endswith(".onnx")]
    gsc = [r for r in onnx if r["asset"].startswith("gsc_")]
    main = [r for r in onnx if not r["asset"].startswith("gsc_")]
    assert len(gsc) == 1 and len(main) == 1, f"the manifest must list exactly one GSC and one main-net ONNX, has {[r['asset'] for r in onnx]}"
    return dict(main=main[0], gsc=gsc[0])


def test_manifest_has_only_the_recommended_models_at_top_level():
    _, rows = _manifest()
    m = _models(rows)
    for r in rows:
        if r["dest"].startswith("models/learned/"):
            assert "/" not in r["dest"][len("models/learned/"):], f"{r['dest']}: only top-level files (obsolete ones are not installed)"
            assert not r["optional"], f"{r['dest']}: no optional (obsolete) rows in the current manifest"
            assert any(r["asset"].startswith(x["asset"]) for x in m.values()), f"{r['asset']} is neither recommended model nor its sidecar"


def test_readme_names_the_manifest_models_and_hashes():
    name, rows = _manifest()
    readme = _read("README.md")
    sec = readme.split("## Models", 1)
    assert len(sec) == 2, "README.md has no '## Models' section"
    sec = sec[1].split("\n## ", 1)[0]
    assert f"tools/models_manifests/{name}.txt" in sec, f"the README's Models section must name the newest manifest {name}"
    for role, r in _models(rows).items():
        assert f"`{r['asset']}`" in sec, f"README.md Models: {role} file {r['asset']} (manifest {name}) is not in the table"
        assert f"`{r['sha'][:12]}`" in sec, f"README.md Models: {role} sha256 {r['sha'][:12]} (manifest {name}) is not in the table"
        assert r["dest"] in sec, f"README.md Models: {role} install path {r['dest']} is not in the table"
    # any other short hash in the table must be one of the manifest's
    shas = {r["sha"][:12] for r in rows}
    for h in re.findall(r"`([0-9a-f]{12})`", sec):
        assert h in shas, f"README.md Models: sha256 {h} is in no row of the manifest {name}"


def test_get_the_models_runbook_agrees():
    name, rows = _manifest()
    doc = _read("docs/runbooks/get-the-models.md")
    assert f"{name}.txt" in doc, f"get-the-models.md must name the newest manifest {name}"
    for role, r in _models(rows).items():
        assert r["asset"] in doc, f"get-the-models.md: {role} file {r['asset']} is not named"


def test_live_path_names_the_recommended_main_net():
    _, rows = _manifest()
    main = _models(rows)["main"]["dest"]
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import preflight_day_one as pf
    assert pf.MAIN_ONNX == main and pf.MAIN_ENGINE == main[:-5] + ".engine"
    import yaml
    cfg = yaml.safe_load(_read("runs/detector/ml_main_net.yaml"))
    assert cfg["params"]["DET_NET_ENGINE"] == main
    launch = _read("ros2_ws/src/aigp_nodes/launch/aigp_launch_common.py")
    m = re.search(r'"model\.main_net_engine": "([^"]+)"', launch)
    assert m and f"onboard/net_engine.py build {main}" in m.group(1), m and m.group(1)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
