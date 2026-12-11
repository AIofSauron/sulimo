"""launch_record.py -- what a run resolved, for the bundle's `launch_settings` (stdlib only).

Nothing the stack loads is chosen silently: the drone and where its name came from, the calibration file, the FC dump, the serial
port, and every model / engine file the graph loads are recorded with the path that was used, where that choice came from and (for a
file) its sha256. tools/ros2/bundle.py writes the bundle-side entries; the launch (ros2_ws/.../aigp_launch_common.py) adds the
launch-side ones (the nets) and merges its own launch-argument record under them (merge()).

An entry is {value, source[, sha256][, missing]}: `value` the path (or the setting), `source` the layer or rule that gave it.
"""
import hashlib
import os


def sha256_file(path, _cache={}):
    """the hex sha256 of a file, or None when it is not a readable file (cached by path, size and mtime within a process)"""
    try:
        st = os.stat(path)
        key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
        if key not in _cache:
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for blk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(blk)
            _cache[key] = h.hexdigest()
        return _cache[key]
    except OSError:
        return None


def entry(value, source, path=None):
    """{value, source} (+ sha256 of `path` when given; missing: True when the file is not there)"""
    e = dict(value=value, source=str(source))
    if path is not None:
        e["sha256"] = sha256_file(path)
        if e["sha256"] is None:
            e["missing"] = True
    return e


def file_entry(path, source):
    return entry(os.path.abspath(path) if path else path, source, path=path)


GSC_DEFAULT_ONNX = "models/learned/gsc_e2l_640x384.qb_int8.onnx"      # the GSC default in every form (Neel 2026-11-17): E2 L INT8 QAT
GSC_DEFAULT_ENGINE = "models/learned/gsc_e2l_640x384.qb_int8.int8.engine"
GSC_OBSOLETE_WARNING = "OBSOLETE GSC model: gsc_e2l_640x384 FP16, superseded by qb INT8 (Neel 2026-11-17)"


_Q2BA_REASON = "Q2bA cut-down main net rejected (Neel 2026-11-17): ~20% fewer accurate fixes than the deployed main net"
# sha256 -> (name, reason, date). A launch whose main-net or GSC file hashes to one of these refuses to start (check_rejected, from
# models()); tools/test_rejected_models.py fails when a tracked file hashes to one. Q2bA on 0185: 1101 accurate frames vs 1368 for the
# deployed net (272 lost), sim 1013 vs 1057, val AP 0.895 vs 0.917.
REJECTED_MODELS = {
    "c6f8c7c5530c46a11af077d59997c2ba24d4af1f075487bf4f22a061184f6d7f": ("q2ba q2_top64.onnx", _Q2BA_REASON, "2026-11-17"),
    "62f18182882a722816ed0de6d9a0c1dc64f4c1978c2ee3f94f21b405aa95659b": ("q2ba q2_top64.fp16.engine", _Q2BA_REASON, "2026-11-17"),
    "901c5b6b3e3e4758c1173ab26c257b1f2b4446dcef8e975552483fbe8d5b3bff": ("q2ba best.pt", _Q2BA_REASON, "2026-11-17"),
    "1ada67300f62a9595886fc49c7140aaa3097fcf24f5f05279cbae6b140532a81": ("q2ba last.pt", _Q2BA_REASON, "2026-11-17"),
}


def check_rejected(entries):
    """raise RuntimeError when any model entry's sha256 is in REJECTED_MODELS (startup only)"""
    for k, e in entries.items():
        hit = REJECTED_MODELS.get((e or {}).get("sha256"))
        if hit:
            raise RuntimeError(f"REJECTED MODEL {hit[0]} ({k}: {e.get('value')}): {hit[1]}")


def newest_manifest(repo):
    """(name, path) of the newest tools/models_manifests/*.txt under `repo` (names sort by date), or (None, None)"""
    d = os.path.join(repo, "tools", "models_manifests")
    try:
        names = sorted(f for f in os.listdir(d) if f.endswith(".txt"))
    except OSError:
        return None, None
    return (names[-1][:-4], os.path.join(d, names[-1])) if names else (None, None)


def read_manifest(path):
    """{install_path: (sha256, optional)} from a manifest: `sha256 size asset install_path [optional]` per line, # comments"""
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            t = line.split()
            if len(t) >= 4 and not line.lstrip().startswith("#"):
                rows[t[3]] = (t[0], len(t) > 4 and t[4] == "optional")
    return rows


def older_manifest_match(repo, rel, sha):
    """name of an OLDER (not the newest) tools/models_manifests/*.txt that lists `rel` with this sha256, else None: a file that was
    a released model once. Callers WARN on it (out of date: git pull, tools/fetch_models.sh, rebuild engines), never refuse."""
    d = os.path.join(repo, "tools", "models_manifests")
    newest, _ = newest_manifest(repo)
    try:
        names = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".txt"))
    except OSError:
        return None
    for n in reversed(names):
        if n == newest:
            continue
        try:
            row = read_manifest(os.path.join(d, n + ".txt")).get(rel)
        except OSError:
            continue
        if row and row[0] == sha:
            return n
    return None


# machine-built files are never in a manifest (engines are built on the machine that runs them: tools/fetch_models.sh)
_MACHINE_BUILT = (".engine", ".plan", ".engine.json", ".plan.json", ".log", ".engine.dcc")


def manifest_warnings(entries, repo):
    """[warning text] for each recorded models/ file whose sha256 differs from the newest manifest's, or that the manifest does not
    list. Engines (machine-built) and files outside models/ are not checked. Returns (manifest name or None, warnings). A mismatch
    or a missing entry only WARNS (a REJECTED model is refused by check_rejected, before this)."""
    name, path = newest_manifest(repo)
    if path is None:
        return None, ["no manifest in tools/models_manifests/ to check the model files against"]
    rows = read_manifest(path)
    by_sha = {v[0]: k for k, v in rows.items()}
    warns = []
    for k, e in sorted(entries.items()):
        if not k.startswith("model.") or not isinstance(e, dict) or e.get("missing") or not e.get("sha256"):
            continue
        val = e.get("value") or ""
        try:
            rel = os.path.relpath(val, repo).replace(os.sep, "/")
        except ValueError:
            rel = val
        if not rel.startswith("models/") or rel.endswith(_MACHINE_BUILT):
            continue
        if rel in rows:
            if rows[rel][0] != e["sha256"]:
                warns.append(f"{k} {rel}: sha256 {e['sha256'][:12]} differs from the manifest {name} ({rows[rel][0][:12]}): "
                             "a different file than the team's; tools/fetch_models.sh --verify-only")
        elif e["sha256"] not in by_sha:
            warns.append(f"{k} {rel}: sha256 {e['sha256'][:12]} is not in the manifest {name} (a file nobody released)")
    return name, warns


def gsc_obsolete(path):
    """True for the superseded E2 L FP16 files (gsc_e2l_640x384.onnx, its .fp16 / .fp32 / DLA engines); qb INT8 and any other net: False"""
    b = os.path.basename(path or "")
    return b.startswith("gsc_e2l_640x384.") and "qb_int8" not in b


def _in_repo(repo, p):
    return p if (not p or os.path.isabs(p)) else os.path.join(repo, p)


def onnx_sidecar(onnx):
    """the ONNX's own sidecar (X.onnx.json) as a dict, None when there is no readable one"""
    import json
    try:
        with open(onnx + ".json", encoding="utf-8") as f:
            sc = json.load(f)
    except (OSError, ValueError):
        return None
    return sc if isinstance(sc, dict) else None


def main_net_engine(net, given, topk, repo):
    """the main net's engine file as native ml_setup.hpp engine_path() chooses it: (path, how). net: the bundle's vision.detector.net
    (backend, engine); given: net_engine:=; topk: net_topk (an int, the C++ default 64 when empty). An ONNX whose sidecar names `topk` K
    (the recommended main net since 2026-11-23 is a top-64 graph) has the engine X.engine, and a net_topk other than K is refused
    (RuntimeError, as the node refuses): it asked for a graph cut from the OBSOLETE full graph."""
    path = (net or {}).get("engine") or ""
    backend = (net or {}).get("backend") or ""
    if given:
        return _in_repo(repo, given), "net_engine:="
    if not path:
        return None, "the bundle has no net engine path"
    if backend == "trt":
        return _in_repo(repo, path), "the bundle's net engine path (backend trt)"
    stem = os.path.splitext(path)[0]
    own_k = int((onnx_sidecar(_in_repo(repo, path)) or {}).get("topk") or 0)
    if own_k > 0:
        if topk != own_k:
            raise RuntimeError(f"net_topk {topk} asks for another graph than the bundle's ONNX {path}, which is a top-{own_k} graph (its engine "
                               f"{stem}.engine). net_topk 0 / 128 ran graphs cut from the full graph sim90_exposure_wide_epoch_1_head_only.onnx, "
                               f"OBSOLETE since 2026-11-23 (models/learned/obsolete/). Give net_topk {own_k} (the default), or net_engine:=PATH "
                               "for another engine")
        return _in_repo(repo, stem + ".engine"), f"the bundle's net engine path (a top-{own_k} ONNX): its install-time engine"
    return _in_repo(repo, stem + (".top%d" % topk if topk > 0 else "") + ".engine"), "the bundle's net engine path (an ONNX): its install-time engine (top%d)" % topk


def models(bundle, repo, net_engine="", net_topk=None, gsc=None, learned=False, gsc_on=False, gsc_cal=True):
    """{key: entry} for every model / engine file the graph loads. learned: the main net runs (ml_detector); gsc_on: gsc_node runs;
    gsc: {onnx, engine, source} the launch resolved (None: gsc_node's own defaults, resolved here as it does)."""
    out = {}
    net = ((bundle.get("vision") or {}).get("detector") or {}).get("net") or {}
    if learned:
        k = 64 if net_topk in (None, "") else int(net_topk)
        eng, how = main_net_engine(net, net_engine, k, repo)
        if eng:
            out["model.main_net_engine"] = file_entry(eng, how)
            out["model.main_net_engine_sidecar"] = file_entry(eng + ".json", how)
            dec = (engine_build(eng) or {}).get("decoder")
            out["model.main_net_decoder"] = entry(dec or "the bundle's decode (" + str(net.get("decode")) + ")",
                                                  "the engine's sidecar `decoder` (ml_setup.hpp driver_config: it replaces the bundle's rtmo_head)"
                                                  if dec else "no `decoder` in the engine's sidecar: the bundle's decode runs")
            if dec == "rtmo_dcc_cpu":         # stage D: the DCC's weights beside the engine (net_engine.py build copies them there)
                out["model.main_net_dcc"] = file_entry(eng + ".dcc", "the stage-D engine's DCC weights (<engine>.dcc)")
        params = (bundle.get("params") or {})

        def p(name):
            v = params.get(name)
            return v.get("value") if isinstance(v, dict) else v
        if net.get("aux_onboard") or p("DET_NET_AUX_ONBOARD"):
            aux = p("DET_NET_AUX_MODEL")
            out["model.aux_head"] = file_entry(_in_repo(repo, aux), "DET_NET_AUX_MODEL (head %s)" % p("DET_NET_AUX_HEAD")) if aux \
                else entry(None, "DET_NET_AUX_ONBOARD is on and DET_NET_AUX_MODEL is not set")
    if gsc_on:
        g = gsc or {}
        onnx = g.get("onnx") or GSC_DEFAULT_ONNX
        eng = g.get("engine") or ""
        src = g.get("source") or "gsc_node default"
        if onnx.endswith((".engine", ".plan")):
            eng = eng or onnx
        elif not eng:
            if onnx.endswith(".qb_int8.onnx"):
                eng = onnx[:-5] + ".int8.engine"
            else:
                eng = onnx[:-5] + ".fp16.engine" if onnx.endswith(".onnx") else onnx + ".fp16.engine"
        out["model.gsc_engine"] = file_entry(_in_repo(repo, eng), src)
        if not onnx.endswith((".engine", ".plan")):
            out["model.gsc_onnx"] = file_entry(_in_repo(repo, onnx), src)
        if gsc_obsolete(onnx) or gsc_obsolete(eng):
            for k in ("model.gsc_engine", "model.gsc_onnx"):
                if k in out:
                    out[k]["obsolete"] = True
        if gsc_cal:
            out["model.gsc_calibration"] = file_entry(os.path.join(repo, "native", "gsc", "calib", "gsc_e2l_calib.json"),
                                                      "gsc_node (fixed path)")
    for k in ("model.main_net_engine", "model.gsc_engine"):      # how each engine was built: its sidecar's TensorRT version and GPU
        if k in out and out[k].get("value") and not out[k].get("missing"):
            bd = engine_build(out[k]["value"])
            out[k]["build"] = bd if bd is not None else "no sidecar beside the engine (built by a node at start-up, or by hand)"
    check_rejected({k: v for k, v in out.items() if k.startswith("model.")})
    name, warns = manifest_warnings(out, repo)
    for w in warns:
        print(f"[aigp launch] WARNING model manifest: {w}", flush=True)
    out["model_manifest"] = entry(("manifest %s: all recorded models match" % name) if not warns else
                                  ("manifest %s: %d warning(s): " % (name, len(warns))) + "; ".join(warns), "tools/models_manifests")
    return out


def merge(existing, launch_rec):
    """The bundle's `launch_settings`: `existing` (bundle.py's resolved facts: drone, calibration, FC dump, port, ...) with the launch's
    own record of its arguments added. Where both name a key, the resolved fact wins and keeps its detail; the launch's source
    replaces the fact's only when a layer gave the argument (not its default)."""
    out = dict(existing or {})
    for k, v in (launch_rec or {}).items():
        if k in out:
            if v.get("source") != "launch default":
                out[k] = dict(out[k], source=v["source"])
        else:
            out[k] = v
    return out


# ------------------------------------------------------------------------------------------------ what code and which binaries flew
def _git(repo, *args, timeout=20):
    """(stdout bytes, error text or None) of `git -C repo args`"""
    import subprocess
    try:
        r = subprocess.run(("git", "-C", repo) + args, capture_output=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        return b"", repr(e)
    return r.stdout, (None if r.returncode == 0 else (r.stderr.decode("utf-8", "replace").strip()[:200] or f"rc={r.returncode}"))


def code_record(repo):
    """The code the launch resolved its run from (read only): the git commit and tree, the branch, the sha256 of the tracked files' diff
    against the commit (`diff_sha256`: the same hash for the same uncommitted edits; None when the tree is clean) and the names of the
    changed and the untracked (not ignored) files, and the sha256 of every built module flight_client/_*.so. `error` says why a part is
    missing (no git, no checkout): never a silent blank."""
    import glob
    out = dict(repo=os.path.abspath(repo), head=None, tree=None, branch=None, dirty=None, diff_sha256=None, changed_files=[],
               untracked=[], modules={}, error=None)
    for key, args in (("head", ("rev-parse", "HEAD")), ("tree", ("rev-parse", "HEAD^{tree}")), ("branch", ("rev-parse", "--abbrev-ref", "HEAD"))):
        o, err = _git(repo, *args)
        out[key] = o.decode().strip() or None
        out["error"] = out["error"] or (f"git {' '.join(args)}: {err}" if err else None)
    if out["head"]:
        d, err = _git(repo, "diff", "HEAD", "--binary", timeout=60)
        names, err2 = _git(repo, "diff", "HEAD", "--name-only")
        un, err3 = _git(repo, "ls-files", "--others", "--exclude-standard")
        out["error"] = out["error"] or err or err2 or err3
        out["changed_files"] = sorted(x for x in names.decode("utf-8", "replace").splitlines() if x)
        out["untracked"] = sorted(x for x in un.decode("utf-8", "replace").splitlines() if x)
        out["diff_sha256"] = hashlib.sha256(d).hexdigest() if d else None
        out["dirty"] = bool(out["changed_files"] or out["untracked"])
    out["source"] = "git at launch"
    if not out["head"]:                  # the board: files were pushed, there is no checkout; sync-drone.sh push sent the laptop's answer
        stamp = _read_stamp(repo)
        if stamp:
            git_error = out["error"]
            out.update({k: stamp.get(k) for k in ("head", "tree", "branch", "dirty", "diff_sha256", "changed_files", "untracked", "pushed_from", "pushed_at")})
            out["error"] = None
            out["source"] = f"{os.path.join(repo, 'code_revision.json')}, written by sync-drone.sh push from {stamp.get('pushed_from')} at {stamp.get('pushed_at')}"
            out["git_error"] = git_error
        else:
            out["source"] = "none: no git checkout and no code_revision.json (sync-drone.sh push writes it)"
    for path in sorted(glob.glob(os.path.join(repo, "flight_client", "_*.so"))):
        out["modules"][os.path.basename(path)] = sha256_file(path)
    return out


def _read_stamp(repo):
    import json
    try:
        with open(os.path.join(repo, "code_revision.json"), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and d.get("head") else None


def binaries(libdir):
    """{name: sha256} of every executable file in the built workspace's lib/<package> (the nodes that run); {} when it is not there"""
    out = {}
    try:
        names = sorted(os.listdir(libdir))
    except OSError:
        return out
    for n in names:
        p = os.path.join(libdir, n)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            out[n] = sha256_file(p)
    return out


_SIDECAR_KEYS = ("sha256", "onnx", "onnx_sha256", "trt_version", "device", "precision", "builder", "input", "built_by_command", "topk",
                 "decoder", "dcc_cpu_sha256", "model_name")


def engine_build(engine):
    """What the engine's sidecar (<engine>.json, written by onboard/net_engine.py when it was built) says about it: the TensorRT version
    and the GPU it was built by / on, its precision, the ONNX it came from, and `sidecar_sha256_matches` (the sidecar's hash of the engine
    is this file's). None when there is no readable sidecar (an engine the node built itself, or one made by hand)."""
    import json
    try:
        with open(engine + ".json", encoding="utf-8") as f:
            sc = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(sc, dict):
        return None
    out = {k: sc.get(k) for k in _SIDECAR_KEYS if k in sc}
    out["sidecar_sha256_matches"] = (sc.get("sha256") == sha256_file(engine)) if sc.get("sha256") else None
    return out


def system_facts():
    """{key: value} of the machine's software at launch, read only: the L4T release (/etc/nv_tegra_release), the kernel, the Python,
    and the TensorRT libraries installed (file names carry the version; which one a node loads is its own log line)"""
    import glob
    import sys
    out = {"l4t_release": _first(open_line("/etc/nv_tegra_release")), "kernel": " ".join(os.uname()[2:4]) if hasattr(os, "uname") else "n/a",
           "python": sys.version.split()[0]}
    libs = set()
    for d in ("/usr/lib/aarch64-linux-gnu", "/usr/lib/x86_64-linux-gnu", "/usr/local/cuda/lib64", "/usr/local/tensorrt/lib"):
        for p in glob.glob(os.path.join(d, "libnvinfer.so*")):
            libs.add(os.path.realpath(p))
    out["libnvinfer_installed"] = sorted(libs) or ["none found in the standard directories"]
    return out


def open_line(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.readline().strip()
    except OSError:
        return ""


def _first(s):
    return s or "n/a"
