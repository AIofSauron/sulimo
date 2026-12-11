#!/usr/bin/env python3
"""preflight_day_one.py -- everything that must be true on the drone BEFORE the first flight at the venue, in one command, each check
PASS / FAIL / WARN / SKIP, a JSON report, a non-zero exit on any FAIL. Nothing is changed on the machine and nothing is armed.

    python3 tools/preflight_day_one.py --drone gollum                 on the drone's Jetson (the day-one command)
    python3 tools/preflight_day_one.py --drone gollum --laptop        dry mode: the drone's hardware checks SKIP, the rest runs here
    python3 tools/preflight_day_one.py --drone gollum --run runs/planned/ml_gsc_course_tilt00_lap60.yaml
                                                                      the run file that will fly (day one's first autonomous run)

The checks, in order:
  1 identity   ~/.drone_name is this drone; its calibration and FC dump are in the checkout
  2 models     every file of the newest manifest (tools/models_manifests/) has its sha256; none is a rejected model
  3 engines    the engines the detector mode loads (v3_gsc, v1pv2_gsc: GSC's; ml_gsc: the main net's and GSC's; ml: the main net's; v3: none) are there, built by this TensorRT (sidecar trt_version), deserialize on this GPU; on a
               failure the exact build command is printed
  4 cuda       CUDA device, architecture, power mode and GPU clock, recorded (nothing is changed; the flight mode is 25 W, Neel
               2026-11-23: 25 W is a PASS, another power mode a WARN that it is not the flight's, an unreadable one a WARN)
  5 camera     2 s of the flight's own camera pipeline (native/camera: the encoder and the BGRx tap): the tap's rate, size, row length and
               clock, a still of it saved beside the report
    programs   ffmpeg and ffprobe (the look's evaluation calls them) are installed
  6 fc         the serial port and the FC over read-only MSP (variant, version, UID, disarmed, the modes the course needs; never arms)
  7 probe      mode_probe measured now (probe_force:=true), never a cached verdict, for the default ml_gsc (--detector-mode v3_gsc / v3 / ml / v1pv2_gsc,
               or a --run file in one of them: the launch never probes those, so this row SKIPs; --all-modes times every mode, below)
  8 replay     a bundled excerpt of a real run (models/probe/day_one_0200: frodo 0200, 30 s, NOT 0185) through the real ROS 2 graph,
               with bench stand-ins when the profile is not what the excerpt was flown under (the default `course`: RATE, camera planned 25 deg;
               the excerpt is ANGLE with a level camera): a RATE FC-mode stand-in, the planned tilt and its table set to the recording's camera
               tilt, DET_CAMERA_TILT_DEG the same (Neel 2026-11-23); every replay row lists them. `--profile course_0185` needs none;
               `drone.launch.py bench_replay:=` with the flight profile's own native_cuda, the default detector mode ml_gsc and probe_strict:=true
               (--detector-mode picks another)
  9 results    of that replay: every node alive, the launch_settings values, capture -> fused p99 < 120 ms, no unexpected ERROR,
               the sequencer's READY, then HOVER / COURSE
 10 course      the run's course (`course:`, default pq1): its fusion map, guidance gates and spline and se3 table all the course's (sha256)
 10 tilt table the flight's `camera_tilt_planned_deg` (se3's heading is planned for one camera tilt) has its table, the table is
               the one planned for that tilt (courses/pq1/traj_loop21_yaw_tilts.json: a per-tilt table or a paced variant), unedited
               (the manifest's sha256); with `course_se3_heading: face_gate` the same is judged of the table's face-gate twin (the
               heading facing the gate flown through, tilt_tables.with_heading), and the row says which heading flies. The flight is `--run`'s run file over its profile, else `--profile`. The tilt itself is measured on the PAD, not here: with the camera pitch on the pad, the takeoff
               is refused when it differs from the planned tilt by more than `--pad-tilt-tol-deg` (2.5), beyond the 10 deg absolute bar
               (`--pad-pitch-max-deg`); the refusal prints both tilts and the table to use. Set the tilt in the run file; this tool
               and the pad never write the FC or the mount.
 11 mode timing --all-modes only: EVERY detector mode (v3_gsc, ml_gsc with the installed main net, v3, ml, v1pv2_gsc) timed with mode_probe at
               30 fps on its own launch bundle, the primary and GSC running concurrently on the canned clip, one mode after the other;
               one comparison table (mode, primary latency p50 / p99, kept up at 30 fps, GSC latency, verdict) printed and written to
               report.json (`mode_table`). ADVISORY: a mode that does not keep up is a WARN, and nothing changes the mode; the run file
               or detector_mode:= picks what flies (docs/runbooks/day-one-preflight.md, "Every mode, timed").

    python3 tools/preflight_day_one.py --drone gollum --all-modes   on the drone, before the first flight: the checks and the table

A check whose hardware is not here SKIPs with the reason (on a laptop: no Jetson, no camera, no serial port); on a Jetson the same
absence is a FAIL. Checks 7-9 are one launch and need the built workspace (ros2_ws/build.sh, docs/runbooks/deploy-and-fly.md section 1b).
The replay plays a recorded run in place of the FC link and the camera: no serial port is opened and no FC is written to.
Offline tooling (Python); it reads no environment variable and sets none."""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "onboard"))
sys.path.insert(0, os.path.join(REPO, "onboard", "msp"))

PASS, FAIL, WARN, SKIP = "PASS", "FAIL", "WARN", "SKIP"
FLIGHT_POWER_MODE = "25W"        # the decided flight mode (Orin NX 25 W; Neel 2026-11-22/23: no MAXN); nvpmodel names it 25W or MODE_25W
MAIN_ONNX = "models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx"      # the ML main net since 2026-11-23 (stage D: decode rtmo_dcc_cpu)
MAIN_ENGINE = "models/learned/sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.engine"
MAIN_DECODE = "rtmo_dcc_cpu"
GSC_ONNX = "models/learned/gsc_e2l_640x384.qb_int8.onnx"
GSC_ENGINE = "models/learned/gsc_e2l_640x384.qb_int8.int8.engine"
EXCERPT = "models/probe/day_one_0200"
PROBE_CLIP = "models/probe/probe_clip.mkv"
VIDEO_FIX = "tools/fetch_models.sh --url https://github.com/AIofSauron/sulimo/releases/download/assets-v1   (the probe/timing *.mkv videos are release assets), then ./sync-drone.sh DRONE push"
COMMON_NODES = ("log_replay_node", "logger_node", "estimator_node", "guidance_node", "sequencer_node")
DEFAULT_DETECTOR_MODE = "ml_gsc"        # the drone's default detector (Neel 2026-11-23: "ML GSC not v3"); v3_gsc stays selectable
# ml (the main net alone) and v1pv2_gsc (V1pV2 + GSC), 2026-12-06 (Neel): v1pv2_gsc loads GSC's engine only, ml the main net's only
ENGINES_FOR_MODE = {"v3_gsc": ("GSC",), "v3": (), "ml_gsc": ("main net", "GSC"), "ml": ("main net",), "v1pv2_gsc": ("GSC",)}   # v3_gsc: no ML main net; v3: no net at all
MODE_NODES = {"v3_gsc": ("vision_node", "gsc_node"), "v3": ("vision_node",), "ml_gsc": ("ml_gsc_node",), "ml": ("ml_vision_node",),
              "v1pv2_gsc": ("vision_node", "gsc_node")}
NO_GSC_MODES = ("v3", "ml")              # the modes without a GSC node (their GSC columns are n/a)


def nodes_for(mode):
    """the processes a bench replay of `mode` starts: the replay and the stack, and the mode's gate nodes"""
    return COMMON_NODES[:1] + MODE_NODES[mode] + COMMON_NODES[1:]
LATENCY_P99_MS = 120.0
MSP_ARM, MSP_ANGLE, MSP_OVERRIDE = 0, 1, 50          # Betaflight permanent box ids (onboard/seqlib/consts.py)
# Betaflight arming blockers that say where the drone is, not how it is set up: ANGLE = tilted past small_angle. A day-one check made
# with the drone held or propped up outside the cage, pointed at the course (2026-11-23), sees it; on the pad it clears. A WARN here,
# never a FAIL: the FC itself still refuses to arm while it is set, and the sequencer's pad checks and the takeoff's tilt refusal are
# unchanged. Every other blocker (RX loss, failsafe, CLI, MSP, calibrating, ...) is still a FAIL.
PLACEMENT_BLOCKERS = ("ANGLE",)


class Report:
    def __init__(self, drone, args):
        self.checks = []
        self.meta = dict(drone=drone, started=time.strftime("%Y-%m-%d %H:%M:%S"), repo=REPO, laptop=bool(args.laptop))

    standin_note = ""

    def add(self, name, status, detail, fix=None, data=None):
        if self.standin_note and name.startswith("replay:"):
            detail += self.standin_note
        self.checks.append(dict(name=name, status=status, detail=detail, **({"fix": fix} if fix else {}), **({"data": data} if data else {})))
        line = f"{status:<5} {name}: {detail.splitlines()[0] if detail else ''}"
        print(line, flush=True)
        for extra in (detail.splitlines()[1:] if detail else []):
            print("        " + extra, flush=True)
        if fix:
            print(f"        fix: {fix}", flush=True)

    def failed(self):
        return [c for c in self.checks if c["status"] == FAIL]


def run(cmd, timeout=30, shell=False):
    """(returncode, stdout+stderr); (None, reason) when the command is not there or times out"""
    try:
        p = subprocess.run(cmd, shell=shell, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except FileNotFoundError:
        return None, "not installed"
    except subprocess.TimeoutExpired:
        return None, f"no answer in {timeout:g} s"


def on_jetson():
    return os.path.exists("/etc/nv_tegra_release")


def hardware_gate(args, what):
    """None when the drone's hardware checks run here, else the SKIP reason"""
    if args.laptop:
        return f"--laptop: {what} needs the drone"
    if not on_jetson():
        return f"not a Jetson (no /etc/nv_tegra_release): {what} needs the drone; --laptop says this is deliberate"
    return None


ANGLE_FIX = ("THE TEAM MUST CHANGE THE FC ON THE DRONE (this tool never writes FC settings): in Betaflight's Modes tab (or the CLI) remove the "
             "always-on ANGLE range -- the line `aux 5 1 4 900 2100` in onboard/fc_config/gollum/2026-09-22_1_acclpf10/dump_all.txt, i.e. ANGLE "
             "on AUX5 over 900-2100 -- so the FC flies RATE when the override switch is on; save, take a new `dump all` into onboard/fc_config/<drone>/")


def profile_fc_mode(profile):
    """the flight profile's top-level fc_mode (acro: RATE, the se3 profile `course`; angle: course_0185)"""
    import yaml
    return str((yaml.safe_load(open(os.path.join(REPO, "runs", profile + ".yaml"), encoding="utf-8")) or {}).get("fc_mode", "angle")).lower()


def run_requires_so3_runaway_off(args):
    """True when the run/profile uses SO(3)/inverted control (matches tools/ros2/bundle.py:423)."""
    import yaml
    cfg = dict(profile_dict(args.profile))
    if getattr(args, "run", None):
        path = args.run if os.path.isabs(args.run) else os.path.join(REPO, args.run)
        try:
            rd = yaml.safe_load(open(path, encoding="utf-8")) or {}
            if isinstance(rd, dict):
                cfg.update(rd)
        except OSError:
            pass
    return bool(cfg.get("course_se3_allow_inverted") or cfg.get("course_se3_tilt_pri"))


def dump_angle_always_on(text):
    """aux lines of the dump that put ANGLE (box id 1) on an AUX channel over its whole range (900-2100)"""
    return re.findall(r"^aux \d+ 1 \d+ 900 2100 .*$", text, re.M)


# ------------------------------------------------------------------------------------------------------ 1 identity
def check_identity(rep, args):
    d = args.drone
    gate = hardware_gate(args, "~/.drone_name")
    if gate:
        rep.add("identity: board name", SKIP, gate)
    else:
        f = os.path.expanduser("~/.drone_name")
        name = open(f, encoding="utf-8").read().strip() if os.path.isfile(f) else ""
        if name == d:
            rep.add("identity: board name", PASS, f"~/.drone_name is {name}")
        else:
            rep.add("identity: board name", FAIL, f"~/.drone_name is {name!r}, not {d!r}: this is not that drone's board",
                    fix=f"./sync-drone.sh {d} name   (only after checking by eye which drone is plugged in)")
    cal = os.path.join(REPO, "calibration", d, "camera_intrinsics.json")
    try:
        c = json.load(open(cal, encoding="utf-8"))
        fx = c.get("fx") or (c.get("K") or [[None]])[0][0] if isinstance(c, dict) else None
        rep.add("identity: calibration", PASS, f"calibration/{d}/camera_intrinsics.json ({'fx %.0f px' % fx if fx else 'read'})")
    except (OSError, ValueError, TypeError) as e:
        rep.add("identity: calibration", FAIL, f"calibration/{d}/camera_intrinsics.json: {e}", fix=f"./sync-drone.sh {d} push")
    from seqlib import link
    try:                                                 # the dump the flight reads: the one named, else the drone's only one, never the newest
        dump, src = link.resolve_fc_dump(d, args.fc_dump, "fc_dump")
    except link.FcDumpError as e:
        rep.add("identity: fc_dump", FAIL, str(e), fix="--fc-dump NAME, and fc_dump: NAME in the run file")
        return None
    if dump is None:
        rep.add("identity: fc_dump", FAIL, f"no onboard/fc_config/{d}/*/dump_all.txt", fix=f"./sync-drone.sh {d} push")
        return None
    mask, text = link.read_dump_config(dump)
    if profile_fc_mode(args.profile) == "acro":
        on = dump_angle_always_on(text)
        if on:
            rep.add("identity: FC in RATE", FAIL, f"profile {args.profile} flies RATE (fc_mode acro) but the saved dump {os.path.relpath(dump, REPO)} "
                    f"still has ANGLE always on ({on[0]!r}).\n" + ANGLE_FIX)
        else:
            rep.add("identity: FC in RATE", PASS, f"the saved dump has no always-on ANGLE range (profile {args.profile} flies RATE)")
    rep.add("identity: fc_dump", PASS if mask == 15 else WARN,
            f"{os.path.relpath(dump, REPO)} ({src}): msp_override_channels_mask {mask}" + ("" if mask == 15 else " (the course flies mask 15)"))
    rt_why = link.runaway_takeoff_problem(dump)
    need_rt_off = run_requires_so3_runaway_off(args)
    rep.add("identity: runaway_takeoff",
            PASS if rt_why is None else (FAIL if need_rt_off else WARN),
            "runaway_takeoff_prevention = OFF in saved dump" if rt_why is None
            else (rt_why if need_rt_off else f"{rt_why} (WARN on legacy upright run; required OFF for SO(3)/inverted runs)"),
            fix=None if rt_why is None else "python3 ~/target/msp/fc_race_setup.py --apply --date YYYY-MM-DD")
    sys.path.insert(0, os.path.join(REPO, "onboard", "msp"))
    import fc_race_setup as frs
    rc = frs.check_dump_file(dump)
    non_rt = [f for f in rc["failures"] if "runaway_takeoff_prevention" not in f]
    rep.add("identity: FC race setup", PASS if not non_rt else WARN,
            "canonical race settings match (acc_lpf_hz=25, 1000 deg/s rates, mask 15)" if not non_rt
            else "; ".join(non_rt),
            fix=None if not non_rt else "python3 ~/target/msp/fc_race_setup.py --apply --date YYYY-MM-DD")
    return dump


# ------------------------------------------------------------------------------------------------------ 2 models
def manifest_rows():
    from seqlib import launch_record as lr
    name, path = lr.newest_manifest(REPO)
    return name, (lr.read_manifest(path) if path else {}), lr


def check_models(rep, args):
    name, rows, lr = manifest_rows()
    if not rows:
        rep.add("models", FAIL, "no manifest in tools/models_manifests/")
        return
    bad, warn, ok = [], [], 0
    sizes = {}
    for line in open(os.path.join(REPO, "tools", "models_manifests", name + ".txt"), encoding="utf-8"):
        t = line.split()
        if len(t) >= 4 and not line.lstrip().startswith("#"):
            sizes[t[3]] = int(t[1])
    for rel, (want, optional) in sorted(rows.items()):
        p = os.path.join(REPO, rel)
        if not os.path.isfile(p):
            (warn if optional else bad).append(f"{rel}: absent" + (" (optional, obsolete)" if optional else ""))
            continue
        got = lr.sha256_file(p)
        if got == want and os.path.getsize(p) == sizes[rel]:
            ok += 1
            continue
        old = lr.older_manifest_match(REPO, rel, got)
        if old:      # a model the team released once, just out of date: never a FAIL (nothing on main may block a flight)
            warn.append(f"{rel}: older model (matches manifest {old}, not {name}): run git pull + tools/fetch_models.sh + rebuild engines")
        elif os.path.getsize(p) != sizes[rel]:
            bad.append(f"{rel}: {os.path.getsize(p)} bytes, manifest {sizes[rel]}")
        else:
            bad.append(f"{rel}: sha256 differs from the manifest {name}")
    rejected = []
    for ext in ("onnx", "engine", "pt", "pth", "plan"):
        for p in glob.glob(os.path.join(REPO, "models", "**", "*." + ext), recursive=True):
            h = lr.sha256_file(p)
            if h in lr.REJECTED_MODELS:
                rejected.append(f"{os.path.relpath(p, REPO)}: REJECTED {lr.REJECTED_MODELS[h][0]}")
    if bad or rejected:
        rep.add("models", FAIL, f"manifest {name}: {ok} files ok; " + "; ".join(bad + rejected),
                fix="tools/fetch_models.sh --from DIR   (docs/runbooks/get-the-models.md); a rejected file: delete it")
    elif warn:
        rep.add("models", WARN, f"manifest {name}: {ok} files match; " + "; ".join(warn))
    else:
        rep.add("models", PASS, f"manifest {name}: all {ok} files match; none rejected")


# ------------------------------------------------------------------------------------------------------ 3 engines
def local_trt(args):
    """(version, why-not): this machine's TensorRT, from its Python module (--trt-root for a pip layout)"""
    try:
        if args.trt_root:
            import net_engine
            net_engine.use_trt_root(args.trt_root)
        import tensorrt as trt
        return trt.__version__, None
    except Exception as e:   # noqa: BLE001 -- any import failure is "not here"
        import net_engine
        rc, out = run([net_engine.find_trtexec(None) or "trtexec", "--version"], 10)   # /usr/src/tensorrt/bin on JetPack, not on PATH
        m = re.search(r"TensorRT v(\d+)(\d\d)(\d\d)", out or "")
        if rc is not None and m:
            return f"{int(m.group(1))}.{int(m.group(2))}.{int(m.group(3))}", None
        return None, f"no tensorrt module ({e.__class__.__name__}) and no trtexec"


def trt_release(v):
    """TensorRT's major.minor.patch from a version string, or None: the sidecar holds three parts (trtexec's log), a Python module
    may say four (JetPack 5's python3-libnvinfer said 8.5.2.2): the build number does not change the engine format"""
    m = re.match(r"\s*(\d+)\.(\d+)\.(\d+)", str(v or ""))
    return tuple(int(x) for x in m.groups()) if m else None


def deserialize(path):
    import tensorrt as trt
    rt = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    with open(path, "rb") as f:
        eng = rt.deserialize_cuda_engine(f.read())
    return eng is not None


def check_engines(rep, args):
    from seqlib import launch_record as lr
    ver, why = local_trt(args)
    specs = [("main net", MAIN_ENGINE, f"python3 onboard/net_engine.py build {MAIN_ONNX} --decode {MAIN_DECODE}"),
             ("GSC", GSC_ENGINE, f"python3 onboard/net_engine.py build {GSC_ONNX} --out {GSC_ENGINE} --precision int8 --decode none")]
    wanted = ENGINES_FOR_MODE.get(args.detector_mode, ("main net", "GSC"))   # only the engines the chosen mode's graph loads
    if getattr(args, "all_modes", False):                                     # --all-modes times every mode: every mode's engines
        wanted = tuple(e for e in ("main net", "GSC") if any(e in ENGINES_FOR_MODE[m] for m in ALL_MODES))
    for what, eng, build in specs:
        p = os.path.join(REPO, eng)
        name = f"engine: {what}"
        if what not in wanted:
            rep.add(name, SKIP, f"detector_mode {args.detector_mode} does not load the {what} engine")
            continue
        miss = (WARN if args.laptop else FAIL)
        if not os.path.isfile(p):
            rep.add(name, miss, f"{eng} is not there" + (" (engines are built on the drone)" if args.laptop else ""), fix=build)
            continue
        side = p + ".json"
        try:
            sc = json.load(open(side, encoding="utf-8"))
        except (OSError, ValueError) as e:
            rep.add(name, FAIL, f"{eng}.json (the sidecar) unreadable: {e}", fix=build)
            continue
        sha = lr.sha256_file(p)
        if sc.get("sha256") != sha:
            rep.add(name, FAIL, f"the sidecar's sha256 is not this file's (a copied or damaged engine)", fix=build)
            continue
        if what == "main net":           # stage D: the sidecar selects the decode; the DCC's weights and the ONNX must be the installed ones
            onnx_sha = lr.sha256_file(os.path.join(REPO, MAIN_ONNX))
            dcc_sha = lr.sha256_file(p + ".dcc")
            bad = ([f"its sidecar's decoder is {sc.get('decoder')!r}, not {MAIN_DECODE!r}"] if sc.get("decoder") != MAIN_DECODE else []) + \
                  ([f"it was built from an ONNX (sha256 {str(sc.get('onnx_sha256'))[:12]}) that is not the installed {MAIN_ONNX}"]
                   if onnx_sha and sc.get("onnx_sha256") != onnx_sha else []) + \
                  ([f"{eng}.dcc (the DCC's weights) is missing or not the sidecar's dcc_cpu_sha256"] if dcc_sha is None or dcc_sha != sc.get("dcc_cpu_sha256") else [])
            if bad:
                rep.add(name, FAIL, f"{eng}: " + "; ".join(bad), fix=build)
                continue
        if ver is None:
            rep.add(name, WARN if args.laptop else FAIL, f"present, sidecar ok (built by TensorRT {sc.get('trt_version')}); this machine's TensorRT is "
                    f"unknown: {why}", fix=build)
            continue
        if trt_release(sc.get("trt_version")) is None or trt_release(sc.get("trt_version")) != trt_release(ver):
            rep.add(name, FAIL, f"built by TensorRT {sc.get('trt_version')}, this machine has {ver}: an engine belongs to one TensorRT version",
                    fix=build)
            continue
        try:
            ok = deserialize(p)
            err = "deserialize_cuda_engine returned None"
        except Exception as e:   # noqa: BLE001
            ok, err = False, f"{e.__class__.__name__}: {e}"
        if ok:
            rep.add(name, PASS, f"{eng}: TensorRT {ver}, sidecar sha256 ok, deserializes on this GPU ({sc.get('device') or 'device not recorded'})")
        else:
            rep.add(name, FAIL, f"{eng} does not deserialize on this GPU: {err}", fix=build)


# ------------------------------------------------------------------------------------------------------ 5b board programs
BOARD_PROGRAMS = (("ffmpeg", "tools/look_eval.py run and tools/ros2/probe_clip.py cut the look's clip"),
                  ("ffprobe", "tools/look_eval.py run counts the look's frames"))


def check_programs(rep, args):
    """the programs the day-one tools call on the board that are not Python: missing on the Jetson is a FAIL, on a laptop a WARN"""
    miss = [f"{p} ({why})" for p, why in BOARD_PROGRAMS if not shutil.which(p)]
    if not miss:
        return rep.add("programs", PASS, ", ".join(p for p, _ in BOARD_PROGRAMS) + " found")
    rep.add("programs", FAIL if on_jetson() and not args.laptop else WARN, "not found: " + "; ".join(miss),
            fix="sudo apt install ffmpeg   (needs internet)")


# ------------------------------------------------------------------------------------------------------ 4 cuda / power
def check_cuda(rep, args):
    data = {}
    rc, out = run(["nvidia-smi", "--query-gpu=name,compute_cap,clocks.sm,clocks.max.sm,driver_version", "--format=csv,noheader"], 15)
    if rc == 0 and out:
        f = [x.strip() for x in out.splitlines()[0].split(",")]
        data.update(device=f[0], arch=f"sm_{f[1].replace('.', '')}", sm_clock=f[2], sm_clock_max=f[3], driver=f[4])
    rc2, nv = run(["nvpmodel", "-q"], 10)
    mode = None
    if rc2 == 0:
        m = re.search(r"NV Power Mode:\s*(\S+)", nv)
        mode = m.group(1) if m else nv.splitlines()[-1] if nv else None
        data["power_mode"] = mode
    for gpu in sorted(glob.glob("/sys/devices/platform/*gpu*/devfreq/*/cur_freq")):
        try:
            data["gpu_clock_hz"] = int(open(gpu).read().strip())
            data["gpu_clock_max_hz"] = int(open(gpu.replace("cur_freq", "max_freq")).read().strip())
        except (OSError, ValueError):
            pass
        break
    if not data:
        rep.add("cuda / power", SKIP, "no nvidia-smi, no nvpmodel, no GPU devfreq: no CUDA device on this machine")
        return
    desc = ", ".join(f"{k} {v}" for k, v in data.items())
    if on_jetson() and not args.laptop and mode and not re.search(r"(^|\D)25\s*W", mode):
        # 25 W is the decided flight mode (Neel 2026-11-23: no MAXN, ever). Anything else is not what flies: the timings measured
        # here (the probe, the replay's latency) are not the flight's, and the pad must not be left in it.
        rep.add("cuda / power", WARN, f"power mode {mode}, not the decided flight mode {FLIGHT_POWER_MODE}: timings measured now are not the "
                f"flight's (nothing is changed here). {desc}", data=data)
    elif on_jetson() and not args.laptop and not mode:
        rep.add("cuda / power", WARN, f"power mode unreadable (nvpmodel -q: {nv}). {desc}", data=data)
    else:
        rep.add("cuda / power", PASS, desc + ("" if mode else " (no nvpmodel: not a Jetson, no power mode)"), data=data)


# ------------------------------------------------------------------------------------------------------ 5 camera
def check_camera(rep, args):
    """5: the camera as the flight runs it: its own class (native/camera), pipeline (the encoder, and the BGRx tap the detector gets beside
    it) and settings, at the run's tap width; what the tap hands out is measured for 2 s"""
    gate = hardware_gate(args, "nvarguscamerasrc")
    if gate:
        rep.add("camera", SKIP, gate)
        return
    if run(["gst-inspect-1.0", "nvarguscamerasrc"], 15)[0] != 0:
        rep.add("camera", FAIL, "gst-inspect-1.0 nvarguscamerasrc: the Argus source is not installed")
        return
    sys.path.insert(0, os.path.join(REPO, "flight_client"))
    try:
        import cv2
        import _camera_native
        import sysid_logger as slog
        from seqlib.args import DEFAULT_CONFIG, load_config
    except ImportError as e:
        rep.add("camera", FAIL, f"the flight's camera class does not import: {e}", fix="native/build.sh camera")
        return
    prof, rf = profile_dict(args.profile), run_file_dict(args)
    tap = int(rf.get("gate_tap_width", prof.get("gate_tap_width", 960)))
    cam = slog.flight_camera(load_config(DEFAULT_CONFIG, args.drone)[1], int(rf.get("camera_fps", prof.get("camera_fps", 0))))
    cam.update(tap=True, tap_width=tap)
    w, h, fps = cam["width"], cam["height"], cam["fps"]
    events, c, pics = [], None, []
    try:
        c = _camera_native.Camera(cam, 1.0, False, None, lambda kind, detail: events.append(f"{kind}: {detail}"))
        c.start()
        first = c.take_tap(10.0)
        t0, n0 = time.monotonic(), c.tapped
        while first and time.monotonic() - t0 < 2.0:
            pic = c.take_tap(0.5)
            if pic:
                pics.append((time.monotonic() - pic[1], pic[2]))
        rate = (c.tapped - n0) / max(time.monotonic() - t0, 1e-6)
        c.poll_bus()
    except RuntimeError as e:
        events.append(str(e))
    finally:
        if c:
            c.stop()                                     # always: Argus keeps the sensor until it is released
    if not pics:
        rep.add("camera", FAIL, f"no tap pictures from {w}x{h}@{fps}: {'; '.join(events) or 'no event'}",
                fix="check the ribbon cable and sensor-id; sudo systemctl restart nvargus-daemon")
        return
    img = pics[-1][1]
    os.makedirs(args.out_dir, exist_ok=True)
    still = os.path.join(args.out_dir, "camera_still.jpg")
    cv2.imwrite(still, img)
    age = sorted(a for a, _ in pics)[len(pics) // 2] * 1e3
    data = dict(still=still, tap_fps=round(rate, 1), tap_size=[img.shape[1], img.shape[0]], tap_stride=c.tap_stride, clock=c.clock_domain,
                picture_age_ms=round(age, 1), events=events)
    what = (f"{w}x{h}@{fps}, the tap {img.shape[1]}x{img.shape[0]} at {rate:.1f} fps, rows of {c.tap_stride} bytes ({4 * img.shape[1]} without "
            f"padding), clock {c.clock_domain}, pictures {age:.0f} ms old when handed out; LOOK at the still: {still}")
    if rate < 0.8 * fps:
        rep.add("camera", FAIL, f"too slow (PREFLIGHT wants 0.8 of {fps} fps): {what}", data=data)
    elif img.std() < 5.0:
        rep.add("camera", WARN, f"an even picture (lens cap? no light?): {what}", data=data)
    else:
        rep.add("camera", PASS, what, data=data)


# ------------------------------------------------------------------------------------------------------ 6 serial + FC
def acc_lag_s(args):
    """ESKF15_ACC_LAG_S as the flight sets it: the run file's params, else its profile's, else params.yaml's default 0"""
    for d in (run_file_dict(args), profile_dict(args.profile)):
        p = d.get("params") or {}
        if "ESKF15_ACC_LAG_S" in p:
            return float(p["ESKF15_ACC_LAG_S"])
    return 0.0


def check_fc(rep, args, dump):
    gate = hardware_gate(args, "the FC's serial port")
    if gate:
        rep.add("fc / serial", SKIP, gate)
        return
    if not os.path.exists(args.port):
        rep.add("fc / serial", FAIL, f"{args.port} does not exist: the FC's UART is not enabled or this is not the board")
        return
    try:
        import msp as mspmod
    except ImportError as e:
        rep.add("fc / serial", FAIL, f"onboard/msp/msp.py does not import (pyserial?): {e}")
        return
    link = mspmod.MSPLink(args.port, args.baud)
    try:
        link.open()
        info = dict(variant=link.fc_variant(), version=link.fc_version(), board=link.board_id(), uid=link.uid(), name=link.craft_name())
        st = link.status()
        ids = link.box_ids()
    except Exception as e:   # noqa: BLE001 -- MSPTimeout / OSError / serial errors alike
        rep.add("fc / serial", FAIL, f"{args.port} @ {args.baud}: {e.__class__.__name__}: {e} (another process holding the port? the FC not powered?)")
        return
    finally:
        try:
            link.close()
        except Exception:   # noqa: BLE001
            pass
    problems = []
    if info["variant"] != "BTFL":
        problems.append(f"FC variant {info['variant']!r}, not BTFL")
    if profile_fc_mode(args.profile) == "acro":
        flags = st.get("flight_mode_flags", 0)
        names = mspmod.box_names_from_ids(ids)
        active = [n for i, n in enumerate(names) if flags >> i & 1]
        info["modes_active"] = active
        if "ANGLE" in active or "HORIZON" in active:
            problems.append(f"profile {args.profile} flies RATE, but the FC has {[m for m in active if m in ('ANGLE', 'HORIZON')]} on with the "
                            f"override switch off (an always-on range).\n" + ANGLE_FIX)
    if st.get("armed"):
        problems.append("the FC is ARMED: disarm it (never armed from here)")
    for need, label in ((MSP_ARM, "ARM"), (MSP_ANGLE, "ANGLE"), (MSP_OVERRIDE, "MSP OVERRIDE")):
        if need not in ids:
            problems.append(f"the FC has no {label} mode (box id {need}) in MSP_BOXIDS")
    blockers = list(st.get("arming_disable_reasons") or [])
    placed = [b for b in blockers if b in PLACEMENT_BLOCKERS]
    if placed:      # where the drone is and how it is held, not its set-up: outside the cage, held or propped up at the course (2026-11-23)
        info["arming_blockers_placement"] = placed
    if [b for b in blockers if b not in PLACEMENT_BLOCKERS]:
        problems.append(f"arming blockers: {[b for b in blockers if b not in PLACEMENT_BLOCKERS]}")
    ver_txt = os.path.join(os.path.dirname(dump), "version.txt") if dump else ""
    if ver_txt and os.path.isfile(ver_txt):
        m = re.search(r"\) (\d+\.\d+\.\d+)", open(ver_txt, encoding="utf-8", errors="replace").readline())
        if m and m.group(1) != info["version"]:
            problems.append(f"firmware {info['version']}, the saved dump is {m.group(1)}")
    rt_warn = None
    if dump:
        from seqlib import link as seqlink
        mask, _ = seqlink.read_dump_config(dump)
        info["dump_mask"] = mask
        if mask != 15:
            problems.append(f"the saved dump's msp_override_channels_mask is {mask}, not 15 (the CLI is not read here: it reboots the FC)")
        lag = acc_lag_s(args)
        why = seqlink.acc_lag_problem(dump, lag)
        info["dump_acc_lpf_hz"] = seqlink.dump_acc_lpf_hz(dump)
        if why:
            problems.append(why)
        info["dump_runaway_takeoff"] = seqlink.dump_runaway_takeoff(dump)
        rt_why = seqlink.runaway_takeoff_problem(dump)
        if rt_why:
            if run_requires_so3_runaway_off(args):
                problems.append(rt_why)
            else:
                rt_warn = f"{rt_why} (WARN on legacy upright run; required OFF for SO(3)/inverted runs)"
    desc = f"{args.port}: {info['variant']} {info['version']} board {info['board']} uid {info['uid']} name {info['name']!r}, disarmed={not st.get('armed')}, " \
           f"{len(ids)} modes, mask {info.get('dump_mask')} (from the dump)"
    note = (f"; arming blocker(s) {placed} (the drone's attitude: tilted past small_angle, as it is when held or propped up outside the "
            "cage -- not a set-up fault; the FC itself refuses to arm until it is level on the pad, unchanged)") if placed else ""
    if rt_warn:
        note += "; " + rt_warn
    rep.add("fc / serial", FAIL if problems else (WARN if (placed or rt_warn) else PASS), desc + ("; " + "; ".join(problems) if problems else "") + note, data=info)


# ------------------------------------------------------------------------------------------------------ 7-9 the replay
def find_setup(args):
    ws = args.ws_setup or os.path.join(REPO, "ros2_ws", "install", "setup.bash")
    return ws if os.path.isfile(ws) else None


def ros_command(args, body):
    """argv of one bash running `body` in a shell that has ROS 2 and the built workspace sourced (their setup scripts are the way ROS finds itself)"""
    return ["bash", "-c", f"source {args.ros_setup} && source {find_setup(args)} && {body}"]


def profile_dict(profile):
    import yaml
    return yaml.safe_load(open(os.path.join(REPO, "runs", profile + ".yaml"), encoding="utf-8")) or {}


STANDINS_FILE = "tools/replay/preflight_standins.yaml"


def excerpt_tilt_deg():
    """(drone the excerpt was flown by, the camera tilt its detectors were told): only to CHECK the pinned stand-ins against.
    Both come from the excerpt's own meta.json (args.drone; camera_pitch.file_deg, the file tilt the recording ran with), which
    travels with the excerpt. Until 2026-12-05 the tilt was looked up in calibration/<that drone>/camera_intrinsics.json, which the
    push does not send for another drone (it sends calibration/<board> only), so on the board the replay rows failed."""
    try:
        meta = json.load(open(os.path.join(REPO, EXCERPT, "meta.json"), encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    drone = (meta.get("args") or {}).get("drone")
    try:
        return drone, float((meta.get("camera_pitch") or {})["file_deg"])
    except (KeyError, TypeError, ValueError):
        return drone, None


def standins(args):
    """The bench stand-ins the replay needs when the flight profile is not what the bundled excerpt was recorded under, or None.
    The excerpt was flown in ANGLE with the camera near level; the `course` profile flies RATE with a camera planned up 25 deg, so
    with it the sequencer could never be READY ("ACRO, no ANGLE") and the pad would refuse the plan. Neel 2026-11-23: "Yes of course
    use the settings that the replay used" and "NOTHING not deterministic": the values are literal, in tools/replay/
    preflight_standins.yaml; nothing is derived or looked up. The excerpt is only CHECKED against them (RuntimeError when it
    disagrees: the replay rows then FAIL). They live here only: the profile, the detectors, the estimator and the sequencer are unchanged."""
    import yaml
    prof = profile_dict(args.profile)
    rate = str(prof.get("fc_mode", "angle")).lower() == "acro"
    tilted = prof.get("camera_tilt_planned_deg") is not None
    if not (rate or tilted):
        return None
    pin = yaml.safe_load(open(os.path.join(REPO, STANDINS_FILE), encoding="utf-8"))
    if os.path.normpath(pin["excerpt"]) != os.path.normpath(EXCERPT):
        raise RuntimeError(f"{STANDINS_FILE} pins stand-ins for {pin['excerpt']}, the preflight replays {EXCERPT}: write its values by hand")
    drone, tilt = excerpt_tilt_deg()
    if drone is None or tilt is None:
        raise RuntimeError(f"{EXCERPT}/meta.json is missing or names no drone / camera_pitch.file_deg: tools/fetch_models.sh "
                           "--verify-only, then ./sync-drone.sh DRONE push")
    if (drone, tilt) != (pin["excerpt_drone"], float(pin["excerpt_camera_tilt_deg"])):
        raise RuntimeError(f"{STANDINS_FILE} pins {pin['excerpt_drone']} at {pin['excerpt_camera_tilt_deg']} deg, the excerpt is "
                           f"{drone!r} at {tilt} deg (its meta.json): a new excerpt needs new stand-ins, written by hand")
    out = dict(rate=rate, items=[], file=STANDINS_FILE)
    if rate:
        out["box_ids"] = [int(b) for b in pin["rate"]["box_ids"]]
        out["items"].append(f"FC mode flags: MSP_BOXIDS from {STANDINS_FILE} (ANGLE id 1 named by unused id 35, i.e. a RATE FC; "
                            "the saved dump is judged by 'identity: FC in RATE', unchanged)")
    if tilted:
        t = pin["tilt"]
        out.update(planned=float(t["camera_tilt_planned_deg"]), table=str(t["course_se3_table"]), tilt=float(t["DET_CAMERA_TILT_DEG"]))
        out["items"].append(f"camera_tilt_planned_deg {out['planned']:g} with {out['table']} (the profile plans "
                            f"{float(prof['camera_tilt_planned_deg']):g}; the recording's camera is {tilt:g} deg, {drone})")
        out["items"].append(f"DET_CAMERA_TILT_DEG {out['tilt']:g} (the detectors are told the recording's camera tilt, not the profile's)")
    return out


def case_file(args, sub=None):
    import yaml
    cases = yaml.safe_load(open(os.path.join(REPO, "tools", "replay", "cases.yaml"), encoding="utf-8"))
    fc = cases["replay"]["gollum_0185"]["fc"]          # what the log does not carry about the FC (a stand-in: no FC is read in a replay)
    box_ids = list(sub["box_ids"]) if sub and sub["rate"] else list(fc["box_ids"])   # the pinned RATE stand-in, else as recorded
    case = dict(run=os.path.join(REPO, EXCERPT), box_ids=box_ids, rc_tuning=fc["rc_tuning"], sensor_flags=fc["sensor_flags"],
                pid_profile=fc["pid_profile"], lead_s=8, first_frame=-1)
    p = os.path.join(args.out_dir, "case.json")
    json.dump(case, open(p, "w", encoding="utf-8"))
    return p


def standin_run_file(args, sub, runs):
    """the run file that carries the stand-ins: the drone, the profile it builds on, the console, the runs dir, then the stand-ins"""
    lines = [f"drone: {args.drone}", f"profile: {args.profile}", "console: all", f"runs_dir: {runs}"]
    if args.fc_dump:
        lines.append(f"fc_dump: {args.fc_dump}")
    if "tilt" in sub:
        lines += [f"camera_tilt_planned_deg: {sub['planned']:g}", f"course_se3_table: {sub['table']}",
                  "params:", f"  DET_CAMERA_TILT_DEG: {sub['tilt']:g}"]
    p = os.path.join(args.out_dir, "standins_run.yaml")
    open(p, "w", encoding="utf-8").write("# preflight bench stand-ins (tools/preflight_day_one.py standins): never flown" + chr(10) + chr(10).join(lines) + chr(10))
    return p


def p99(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(0.99 * len(xs)))] if xs else None


def check_replay(rep, args):
    """7-9; every replay row says plainly when the replay ran with the bench stand-ins, and lists them"""
    try:
        sub = standins(args)
    except Exception:   # noqa: BLE001 -- the replay row itself reports why the stand-ins could not be made
        sub = None
    rep.meta["replay_standins"] = sub      # the exact values the replay ran with, in report.json (None: none applied)
    rep.standin_note = (" [BENCH STAND-INS, this replay only (the bundled excerpt is not the flight profile's recording): " + "; ".join(sub["items"]) + "]") if sub else ""
    try:
        _check_replay(rep, args)
    finally:
        rep.standin_note = ""


def _check_replay(rep, args):
    names = ("probe", "replay: launch", "replay: nodes alive", "replay: launch_settings", "replay: capture->fused", "replay: errors",
             "replay: sequencer")
    if args.skip_replay:
        for n in names:
            rep.add(n, SKIP, "--skip-replay")
        return
    # on the drone's Jetson the graph that flies must have run here: no ROS 2, no built workspace or no excerpt is a FAIL there, never
    # a SKIP that lets the verdict say READY with no graph (audit 2026-12-05 finding 5); on a laptop (or --laptop) it stays a SKIP
    absent = FAIL if on_jetson() and not args.laptop else SKIP
    # a Drive-only *.mkv (the probe clip, the excerpt's camera.mkv) missing after the in-repo fetch is only a WARN (SKIP on a laptop):
    # nothing on main may block a flight; the check that needs the clip cannot run until it is fetched
    absent_video = WARN if on_jetson() and not args.laptop else SKIP
    if not os.path.isfile(args.ros_setup):
        for n in names:
            rep.add(n, absent, f"no ROS 2 ({args.ros_setup})",
                    fix="sudo bash ros2_ws/install_deps.sh (needs internet), then ros2_ws/build.sh (docs/runbooks/deploy-and-fly.md section 1b)")
        return
    if not find_setup(args):
        for n in names:
            rep.add(n, absent, f"no built workspace ({args.ws_setup or 'ros2_ws/install/setup.bash'})",
                    fix="ros2_ws/build.sh (docs/runbooks/deploy-and-fly.md section 1b)")
        return
    ex = os.path.join(REPO, EXCERPT)
    if not (os.path.isfile(os.path.join(ex, "flight.aigplog")) and os.path.isfile(os.path.join(ex, "camera.mkv"))):
        for n in names:
            only_video = os.path.isfile(os.path.join(ex, "flight.aigplog")) and not os.path.isfile(os.path.join(ex, "camera.mkv"))
            rep.add(n, absent_video if only_video else absent, f"no bundled excerpt {EXCERPT}/" + (" camera.mkv (a Drive-only video, not in git)" if only_video else ""),
                    fix=VIDEO_FIX if only_video else "on the laptop: tools/fetch_models.sh --from DIR, then ./sync-drone.sh DRONE push")
        return
    if args.detector_mode == "ml_gsc" and not os.path.isfile(os.path.join(REPO, PROBE_CLIP)):
        for n in names:
            rep.add(n, absent_video, f"no {PROBE_CLIP}: mode_probe needs its clip (a Drive-only video, not in git)", fix=VIDEO_FIX)
        return
    runs = os.path.join(args.out_dir, "replay_runs")
    shutil.rmtree(runs, ignore_errors=True)
    os.makedirs(runs)
    sub = standins(args)
    case = case_file(args, sub)
    strict = "false" if args.advisory_probe else "true"
    probed = args.detector_mode == "ml_gsc"        # the launch probes ml_gsc only; v3_gsc / v3 / ml / v1pv2_gsc are never probed by it
    probe_args = f"probe:=true probe_force:=true probe_strict:={strict} probe_timeout_s:=300 " if probed else "probe:=false "
    if sub:
        who = f"run:={standin_run_file(args, sub, runs)}"
    else:
        dump = f" --fc-dump {args.fc_dump}" if args.fc_dump else ""
        who = f"args:=\"--drone {args.drone} --profile {args.profile} --runs-dir {runs} --console all{dump}\""
    launch = f"ros2 launch aigp_nodes drone.launch.py verbose:=true detector_mode:={args.detector_mode} bench_replay:={case} {probe_args}{who}"
    log = os.path.join(args.out_dir, "replay_launch.log")
    t0 = time.monotonic()
    print(f"      (running the replay: {launch.split(' args:=')[0].split(' run:=')[0]} ...; at most {args.replay_timeout} s)", flush=True)
    with open(log, "w", encoding="utf-8") as lf:
        try:
            p = subprocess.run(ros_command(args, f"cd {REPO} && {launch}"), stdout=lf, stderr=subprocess.STDOUT,
                               timeout=args.replay_timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = None
    dt = time.monotonic() - t0
    text = open(log, encoding="utf-8", errors="replace").read()
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text)
    # 7: the probe, measured now
    lat = os.path.join(runs, "mode_probe", "latest.json")
    pv = None
    if os.path.isfile(lat):
        pv = json.load(open(lat, encoding="utf-8"))
    if not probed:
        rep.add("probe", SKIP, f"detector_mode {args.detector_mode} is never probed by the launch (it probes ml_gsc only; --all-modes times every mode; docs/runbooks/mode-probe.md)")
    elif pv is None:
        m = re.search(r"probe_strict.*?(failed|could not run): ([^\n]*)", clean)
        rep.add("probe", FAIL, ("mode_probe did not give a verdict: " + (m.group(0)[:300] if m else "see " + log)),
                fix="docs/runbooks/mode-probe.md; python3 onboard/net_engine.py build ... if an engine is missing")
    elif pv.get("cached"):
        rep.add("probe", FAIL, f"the verdict was a cached one (age {pv.get('cached_age_s')} s) although probe_force:=true: the force did not reach the probe")
    else:
        meas = (pv.get("measurements") or {})
        main = ((meas.get("main") or {}).get("processing_ms") or {}).get("p99")
        det = f"choice {pv.get('choice')}, measured now in {pv.get('elapsed_s', 0):.0f} s, power mode {(pv.get('inputs') or {}).get('power_mode') or 'n/a'}" + \
              (f", main net p99 {main:.1f} ms" if isinstance(main, (int, float)) else "")
        if pv.get("choice") == "ml_gsc":
            rep.add("probe", PASS, det, data=dict(verdict=lat))
        else:
            rep.add("probe", FAIL, f"ml_gsc may not keep up here: {'; '.join(pv.get('reasons') or [])} ({det})", data=dict(verdict=lat),
                    fix="a busy machine fails this too: stop other jobs and run again; docs/runbooks/mode-probe.md")
    # 8: the launch itself
    aborted = probed and "probe_strict:=true" in clean and "RuntimeError" in clean
    if rc is None:
        rep.add("replay: launch", FAIL, f"did not finish in {args.replay_timeout} s (log {log})")
    elif aborted:
        rep.add("replay: launch", FAIL, f"aborted by the strict self-check before any node started (log {log})")
    elif rc != 0:
        rep.add("replay: launch", FAIL, f"launch exited {rc} after {dt:.0f} s (log {log})")
    else:
        rep.add("replay: launch", PASS, f"the real graph ran the bundled excerpt to its end in {dt:.0f} s (native_cuda from the profile, detector_mode {args.detector_mode}" + (f", probe_strict {strict})" if probed else ")"))
    rundirs = sorted(os.path.dirname(f) for f in glob.glob(os.path.join(runs, "*", "flight.aigplog")))
    rundir = rundirs[-1] if rundirs else None
    # 9: results
    NODES = nodes_for(args.detector_mode)
    alive = [n for n in NODES if re.search(rf"\[{n}-\d+\]: process started", clean)]
    died = re.findall(r"\[(\w+)-\d+\]: process has died[^\n]*", clean)
    if rc is None or aborted:
        rep.add("replay: nodes alive", FAIL, "no graph ran")
    elif len(alive) < len(NODES) or died:
        rep.add("replay: nodes alive", FAIL, f"started {len(alive)}/{len(NODES)}: missing {[n for n in NODES if n not in alive]}; died {sorted(set(died))}")
    else:
        rep.add("replay: nodes alive", PASS, f"all {len(NODES)} nodes started and none died: {', '.join(NODES)}")
    if not rundir:
        for n in ("replay: launch_settings", "replay: capture->fused", "replay: errors", "replay: sequencer"):
            rep.add(n, FAIL, "the replay wrote no run directory")
        return
    rep_results(rep, args, rundir, clean)


def rep_results(rep, args, rundir, clean):
    # launch_settings (the bundle every run copies)
    try:
        b = json.load(open(os.path.join(rundir, "bundle.json"), encoding="utf-8"))
        ls = b.get("launch_settings") or {}
        v = lambda k: (ls.get(k) or {}).get("value")   # noqa: E731
        prof = yaml_profile_native_cuda(args.profile)
        probed = args.detector_mode == "ml_gsc"
        got = {"detector_mode": v("detector_mode"), "native_cuda": (b.get("seq") or {}).get("native_cuda")}
        want = {"detector_mode": args.detector_mode, "native_cuda": prof}
        if probed:
            got["probe_strict"] = v("probe_strict")
            want["probe_strict"] = "true" if not args.advisory_probe else "false"
        wrong = [f"{k} is {got[k]!r}, want {w!r}" for k, w in want.items() if got[k] is not None and str(got[k]).lower() != str(w).lower()]
        absent = [k for k in want if got[k] is None]
        models = {k: x["sha256"][:10] for k, x in ls.items() if k.startswith("model.") and isinstance(x, dict) and x.get("sha256")}
        # a FILE entry (launch_record.file_entry: it carries `sha256`) whose file is not there; a value entry (model.main_net_decoder: the
        # engine sidecar's decoder name, launch_record.entry without a path) has no file and no sha256, and is not a missing file
        nomodel = [k for k, x in ls.items() if k.startswith("model.") and isinstance(x, dict) and (x.get("missing") or ("sha256" in x and not x["sha256"]))]
        man = (ls.get("model_manifest") or {}).get("value", "")
        probs = wrong + [f"{k} not recorded" for k in absent] + [f"{k}: file missing" for k in nomodel]
        if "warning" in man:
            probs.append(man)
        rep.add("replay: launch_settings", FAIL if probs else PASS,
                ("; ".join(probs)) if probs else f"detector_mode {args.detector_mode}, native_cuda {prof}" + (f", probe_strict {want['probe_strict']}" if probed else "") + f", v3_cuda_active "
                f"{v('v3_cuda_active') or 'n/a (the learned detector)'}; {len(models)} model files recorded with sha256; {man}", data=dict(models=models))
    except (OSError, ValueError) as e:
        rep.add("replay: launch_settings", FAIL, f"no readable bundle.json in {rundir}: {e}")
    # capture -> fused
    try:
        from topic_log import iter_records
        lat = []
        for r in iter_records(os.path.join(rundir, "flight.aigplog"), on_truncated="stop"):
            if r["type"] == "data" and r["topic"] == "mapgate":
                d = dict(zip(r["fields"], r["values"]))
                if d.get("t_cap") and d["t_cap"] > 0 and d.get("accepted"):     # a row the filter used: its log time less its capture time
                    lat.append((r["timestamp_ns"] * 1e-9 - d["t_cap"]) * 1000.0)
        q = p99(lat)
        if q is None:
            rep.add("replay: capture->fused", FAIL, "no fused rows (mapgate) in the replay's log: the detector produced nothing the filter used")
        else:
            rep.add("replay: capture->fused", PASS if q < LATENCY_P99_MS else FAIL,
                    f"p99 {q:.0f} ms over {len(lat)} fused rows (limit {LATENCY_P99_MS:g} ms)" + ("" if q < LATENCY_P99_MS else
                    "; a busy machine adds to this: run with nothing else going"), data=dict(p99_ms=q, n=len(lat)))
    except Exception as e:   # noqa: BLE001
        rep.add("replay: capture->fused", FAIL, f"could not read the log: {e}")
    # errors
    errs = [l for l in clean.splitlines() if re.search(r"\[(ERROR|FATAL)\]", l)]
    ev = os.path.join(rundir, "events.txt")
    evt = open(ev, encoding="utf-8", errors="replace").read().splitlines() if os.path.isfile(ev) else []
    errs += [l.strip() for l in evt if re.match(r"\s*[\d.]+\s+(error|fatal)\b", l)]
    unexpected = [l for l in errs if not any(re.search(a, l) for a in EXPECTED_ERRORS)]
    rep.add("replay: errors", FAIL if unexpected else PASS,
            (f"{len(unexpected)} unexpected: " + " | ".join(l[:160] for l in unexpected[:4])) if unexpected else
            f"no unexpected ERROR (launch log and events; {len(errs)} expected)")
    # the sequencer
    phases = [(float(m.group(1)), m.group(2)) for m in (re.match(r"\s*([\d.]+)\s+phase\s+(\w+)", l) for l in evt) if m]
    seq = [p for _, p in phases]
    verdict = [l for l in evt if re.match(r"\s*[\d.]+\s+verdict\s", l)]
    fails = [l.strip() for l in evt if re.search(r"\scheck\s+FAIL\s", l)]
    ready = any("READY" in l and "not ready" not in l for l in verdict)
    if ready and ("HOVER" in seq or "COURSE" in seq):
        rep.add("replay: sequencer", PASS, f"READY, then {' -> '.join(dict.fromkeys(seq))}")
    elif ready:
        rep.add("replay: sequencer", FAIL, f"READY but then only {' -> '.join(dict.fromkeys(seq))} (no HOVER / COURSE in the excerpt)")
    else:
        rep.add("replay: sequencer", FAIL, f"never READY: {verdict[-1].strip() if verdict else 'no verdict'}; "
                + (" | ".join(l[:150] for l in fails[-5:]) or "no failing check recorded"))


EXPECTED_ERRORS = ()


def yaml_profile_native_cuda(profile):
    import yaml
    d = yaml.safe_load(open(os.path.join(REPO, "runs", profile + ".yaml"), encoding="utf-8")) or {}
    return str((d.get("args") or d).get("native_cuda", "allow"))


def run_file_dict(args):
    """the run file named by --run (a runs/planned/*.yaml), or {} without one"""
    import yaml
    if not getattr(args, "run", None):
        return {}
    path = args.run if os.path.isabs(args.run) else os.path.join(REPO, args.run)
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def check_tilt_table(rep, args):
    """10: the flight's planned camera tilt has its heading table, the table is the one planned for that tilt, and it is the file the
    manifest hashed. The flight is --run's run file over its profile (the run file's keys outrank the profile's), else the profile."""
    from seqlib import tilt_tables
    try:
        prof, run = profile_dict(args.profile), run_file_dict(args)
    except OSError as e:
        return rep.add("tilt table", WARN, f"{args.run or args.profile} unreadable ({e})")
    who = args.run or args.profile
    planned = run.get("camera_tilt_planned_deg", prof.get("camera_tilt_planned_deg"))
    if planned is None:
        return rep.add("tilt table", SKIP, f"{who} names no camera_tilt_planned_deg (no planned tilt, no pad tilt check)")
    planned = float(planned)
    named = run.get("course_se3_table", prof.get("course_se3_table"))
    try:
        from seqlib import course
        man = course.manifest(course.load(run.get("course", prof.get("course"))))   # the run's course's tables (PQ1: the global manifest)
        _, table = tilt_tables.resolve(planned, named, man)      # the startup's own pairing: a table planned for another tilt is refused
        heading = run.get("course_se3_heading", prof.get("course_se3_heading")) or "table"
        table = tilt_tables.with_heading(table, heading, man)     # course_se3_heading face_gate: the table's face-gate twin, as the parser
        table = table if os.path.isabs(table) else os.path.join(REPO, table)
        rel = os.path.relpath(table, REPO).replace(os.sep, "/")
        entry = man["tables"].get(f"{planned:g}")
        if entry and os.path.realpath(table) == os.path.realpath(os.path.join(REPO, os.path.dirname(man["pattern"]), entry["file"])):
            want = entry["sha256"]
        elif os.path.basename(table) in (man.get("paced") or {}):          # a paced variant (make_tilt_tables.py --paced)
            want = man["paced"][os.path.basename(table)]["sha256"]
        else:
            return rep.add("tilt table", FAIL, f"{who}: {rel} pairs with {planned:g} deg but the manifest holds no sha256 for it",
                           fix="python3 tools/traj/make_tilt_tables.py (--paced NAME for a paced variant)")
    except (tilt_tables.TiltTableError, KeyError, ValueError) as e:      # ValueError: seqlib.course.CourseError
        return rep.add("tilt table", FAIL, f"{who}: planned camera tilt {planned:g} deg has no table: {e}",
                       fix="python3 tools/traj/make_tilt_tables.py")
    if not os.path.isfile(table):          # on the board: the push did not send it (sync-drone.sh sends traj_loop21_yaw*.csv)
        return rep.add("tilt table", FAIL, f"{rel} is missing",
                       fix=f"on the laptop: ./sync-drone.sh {getattr(args, 'drone', None) or 'DRONE'} push (it sends every table)")
    if tilt_tables.table_sha256(table) != want:
        paced = (man.get("paced") or {}).get(os.path.basename(table), {}).get("made_with")
        return rep.add("tilt table", FAIL, f"{rel} does not match the manifest's sha256 (edited or regenerated alone)",
                       fix=paced or "python3 tools/traj/make_tilt_tables.py")
    return rep.add("tilt table", PASS, f"{who}: planned camera tilt {planned:g} deg, table {rel} (heading "
                   f"{'face_gate: faces the gate flown through' if heading == 'face_gate' else 'table: as planned, the look-ahead'}); the pad refuses "
                   f"the takeoff if the camera it measures is more than the flight's pad_tilt_tol_deg from {planned:g} (measure it on the pad, not here)")


def check_course(rep, args):
    """10 (course): ONE COURSE (onboard/seqlib/course.py, 2026-12-06): the run's `course` (default pq1) and every file of it the flight
    uses -- the fusion's map, guidance's gates and spline, the se3 table -- are that course's, by sha256, the table planned on its map
    and spline. The same judgement start_sequence's parser, bundle.py and the drone launch make."""
    from seqlib import course, tilt_tables
    try:
        prof, run = profile_dict(args.profile), run_file_dict(args)
    except OSError as e:
        return rep.add("course", WARN, f"{args.run or args.profile} unreadable ({e})")
    who = args.run or args.profile

    def get(k):
        return run.get(k, prof.get(k))
    name = get("course") or course.DEFAULT
    se3 = get("law") == "course" and get("course_law") == "se3"
    table = get("course_se3_table")
    try:
        if se3 and not table and get("camera_tilt_planned_deg") is not None:      # derived from the tilt, as the parser does
            table = tilt_tables.table_for_tilt(float(get("camera_tilt_planned_deg")), course.manifest(course.load(name)))
        if se3:                                                  # course_se3_heading face_gate: its face-gate twin, as the parser does
            table = tilt_tables.with_heading(table, get("course_se3_heading") or "table", course.manifest(course.load(name)))
        r = course.resolve_run(name, get("gate_map_file"), get("course_knots"), table, se3=se3)
    except (course.CourseError, tilt_tables.TiltTableError) as e:
        return rep.add("course", FAIL, f"{who}: {e}", fix="name the course the files belong to (`course:` in the run file), or make "
                       "the course again from its walk (tools/course/walked_course.py)")
    rec = course.record(r)
    return rep.add("course", PASS, f"{who}: course {name}: map {rec['map']}, fusion map {rec['fusion_map']}, spline {rec['knots']}"
                   + (f", se3 table {rec['table']}" if se3 else "") + ": all the course's own (sha256)", data=rec)


# ------------------------------------------------------------------------------------------------------ 11 every mode, timed (--all-modes)
# The team measures every detector mode on the Orin at 25 W before the first flight and picks the mode from these numbers (Neel
# 2026-11-23: "We'll be able to test all of these models before we actually fly them on the first day"). ADVISORY: the table changes
# nothing; the mode that flies is the run file's / the launch argument's, and a mode that does not keep up is a WARN, never a FAIL.
# Each mode is mode_probe on its own launch bundle (the flight profile, the mode's options and node parameters, as the drone launch
# makes it), the primary and GSC running CONCURRENTLY on the canned clip at 30 fps, one mode after the other, never two at once.
ALL_MODES = ("v3_gsc", "ml_gsc", "v3", "ml", "v1pv2_gsc")      # the table's rows, in this order (ml and v1pv2_gsc since 2026-12-06)
TIMING_HZ = 30.0                           # the floor the table is judged against (Neel 2026-11-11: >= 30 fps, 33.3 ms)
PROBE_TIMEOUT_S = 300                      # per mode, engine builds included (the replay's probe has the same)
PRIMARY = {"v3_gsc": "V3", "ml_gsc": "main net", "v3": "V3", "ml": "main net", "v1pv2_gsc": "V1pV2"}
TABLE_COLUMNS = ("mode", "primary", "form", "primary latency p50 / p99 ms", "kept up at 30 fps", "GSC latency p50 / p99 ms",
                 "GSC solved / s", "CPU cores", "verdict")


def probe_exe(args):
    """the built workspace's mode_probe, where the launch finds it (get_package_prefix: colcon's isolated install/aigp_nodes/, else a
    merged install/), or None"""
    setup = find_setup(args)
    if not setup:
        return None
    inst = os.path.dirname(setup)
    cands = [os.path.join(inst, "aigp_nodes", "lib", "aigp_nodes", "mode_probe"), os.path.join(inst, "lib", "aigp_nodes", "mode_probe")]
    return next((c for c in cands if os.path.isfile(c)), cands[0])


def mode_bundle_cmd(args, mode, out, runs):
    """the bundle the drone launch makes for `mode` on the flight profile (tools/ros2/bundle.py, as the launch's _make_bundle)"""
    return [sys.executable, "-s", os.path.join(REPO, "tools", "ros2", "bundle.py"), "--launch", "drone", "--set", f"detector_mode={mode}",
            "--out", out, "--", "--drone", args.drone, "--profile", args.profile, "--runs-dir", runs] + (["--fc-dump", args.fc_dump] if args.fc_dump else [])


def _launch_value(bundle, key, default):
    v = (bundle.get("launch_args") or {}).get(key)
    if isinstance(v, (list, tuple)):
        v = v[0] if v else None
    elif isinstance(v, dict):
        v = v.get("value")
    return default if v is None else v


def mode_probe_cmd(args, mode, bundle_path, bundle, verdict, out_dir, clip=None):
    """mode_probe's argv for `mode`: measured now (--force 1), at 30 fps, the form the launch runs, the GSC net the bundle names;
    every other timing-shaping setting is the bundle's node_params (--require-node-params 1, as the drone launch's self-check).
    `clip`: another clip with its .pose.csv (tools/look_eval.py: one cut from a recorded look); default the canned PROBE_CLIP"""
    one = mode == "ml_gsc" and str(_launch_value(bundle, "ml_gsc_combined", "true")).lower() == "true"
    cmd = [probe_exe(args), "--bundle", bundle_path, "--repo", REPO, "--clip", clip or os.path.join(REPO, PROBE_CLIP), "--mode", mode,
           "--camera-hz", "%g" % TIMING_HZ, "--timeout-s", str(PROBE_TIMEOUT_S), "--force", "1", "--verdict", verdict, "--out-dir", out_dir,
           "--require-node-params", "1", "--form", "one" if one else "two"]
    if mode not in NO_GSC_MODES:
        g = (bundle.get("node_params") or {}).get("gsc") or {}
        cmd += ["--gsc-onnx", str(g.get("gsc_onnx") or GSC_ONNX), "--gsc-engine", str(g.get("gsc_engine") or GSC_ENGINE)]
    if args.probe_green_sms:
        cmd += ["--gsc-green-sms", str(args.probe_green_sms)]
    return cmd


def _r(x, nd=1):
    return round(float(x), nd) if isinstance(x, (int, float)) and x == x else None


def _pair(st):
    st = st or {}
    return [_r(st.get("p50")), _r(st.get("p99"))]


def mode_row(mode, verdict, why=None):
    """one row of the table from a mode_probe verdict (None: the probe gave none, `why` says why). Pure: the same verdict gives the
    same row, its numbers rounded (0.1 ms, 0.001 of the frames), so the record does not depend on dict order or float noise."""
    row = dict(mode=mode, primary=PRIMARY[mode], form=None, primary_latency_ms=[None, None], primary_processing_p99_ms=None,
               kept_up_frac=None, presented=None, processed=None, gsc_latency_ms=None, gsc_solved_hz=None, cpu_cores=None,
               keeps_up=None, verdict="could not run: " + (why or "no verdict"), reasons=[why or "no verdict"], cached=None,
               power_mode=None, device=None, gsc_green_sms=None)
    if not isinstance(verdict, dict) or "pass" not in verdict:
        return row
    meas = verdict.get("measurements") or {}
    inp = verdict.get("inputs") or {}
    m = meas.get("main") or {}
    g = meas.get("gsc") if mode not in NO_GSC_MODES else None
    reasons = [str(r) for r in verdict.get("reasons") or []]
    ok = bool(verdict.get("pass"))
    row.update(form=inp.get("form"), primary_latency_ms=_pair(m.get("latency_ms")),
               primary_processing_p99_ms=_r((m.get("processing_ms") or {}).get("p99")),
               kept_up_frac=_r(m.get("processed_frac"), 3), presented=m.get("presented"), processed=m.get("processed"),
               gsc_latency_ms=_pair(g.get("latency_ms")) if isinstance(g, dict) else None,
               gsc_solved_hz=_r(g.get("solved_hz")) if isinstance(g, dict) else None,
               cpu_cores=_r((meas.get("cpu") or {}).get("children_cores"), 2), keeps_up=ok,
               verdict="keeps up" if ok else ("may NOT keep up: " + (reasons[0] if reasons else "a check failed")),
               reasons=reasons, cached=bool(verdict.get("cached")), power_mode=inp.get("power_mode") or None,
               device=inp.get("device") or None, gsc_green_sms=inp.get("gsc_green_sms"))
    if any(r.startswith("error: ") for r in reasons):
        row["verdict"] = "could not run: " + reasons[0][len("error: "):]
        row["keeps_up"] = None
    return row


def _cell(v, unit=""):
    if v is None:
        return "-"
    if isinstance(v, list):
        return " / ".join("-" if x is None else f"{x:g}" for x in v)
    if isinstance(v, float):
        return f"{v:g}{unit}"
    return f"{v}{unit}"


def mode_table_text(rows):
    """the comparison table as printed (fixed column order, the rows in ALL_MODES order)"""
    cells = [list(TABLE_COLUMNS)]
    for r in rows:
        kept = "-" if r["kept_up_frac"] is None else f"{100 * r['kept_up_frac']:.1f} % ({r['processed']}/{r['presented']})"
        form = (r["form"] or "-").split(" (")[0]
        cells.append([r["mode"], r["primary"], form, _cell(r["primary_latency_ms"]), kept,
                      _cell(r["gsc_latency_ms"]) if r["mode"] not in NO_GSC_MODES else "n/a (no GSC)", _cell(r["gsc_solved_hz"]) if r["mode"] not in NO_GSC_MODES else "n/a",
                      _cell(r["cpu_cores"]), r["verdict"][:110]])
    w = [max(len(c[i]) for c in cells) for i in range(len(TABLE_COLUMNS))]
    lines = ["  ".join(c[i].ljust(w[i]) for i in range(len(c))).rstrip() for c in cells]
    lines.insert(1, "  ".join("-" * x for x in w))
    return "\n".join(lines)


def mode_table(rows, args):
    """report.json's `mode_table`: the rows, the text and what they were measured against. Advisory."""
    return dict(advisory=True, camera_hz=TIMING_HZ, budget_ms=round(1000.0 / TIMING_HZ, 1), profile=args.profile,
                flown_mode_is="the run file's / the launch's detector_mode (default ml_gsc); this table changes nothing",
                probe_green_sms=args.probe_green_sms, modes=list(ALL_MODES), rows=rows, text=mode_table_text(rows))


def check_all_modes(rep, args):
    """11 (--all-modes): every detector mode timed with mode_probe (the primary beside GSC, concurrently, at 30 fps), one comparison table"""
    rows = []
    why = None
    if not os.path.isfile(args.ros_setup) or not find_setup(args):
        why = f"no ROS 2 ({args.ros_setup}) or no built workspace (ros2_ws/build.sh, docs/runbooks/deploy-and-fly.md section 1b)"
    elif not os.access(probe_exe(args) or "", os.X_OK):
        why = f"no mode_probe at {probe_exe(args)} (the workspace was built without TensorRT / nvcc?)"
    elif not os.path.isfile(os.path.join(REPO, PROBE_CLIP)):
        why = f"no {PROBE_CLIP} (release-asset video): tools/fetch_models.sh --url https://github.com/AIofSauron/sulimo/releases/download/assets-v1"
    base = os.path.join(args.out_dir, "mode_table")
    for mode in ALL_MODES:
        name = f"mode timing: {mode}"
        if why:
            rows.append(mode_row(mode, None, why))
            rep.add(name, SKIP if args.laptop or not on_jetson() else WARN, why)   # advisory: never a FAIL (checks 7-9 fail on it)
            continue
        d = os.path.join(base, mode)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        bpath, vpath = os.path.join(d, "bundle.json"), os.path.join(d, "verdict.json")
        print(f"      (timing {mode}: mode_probe at {TIMING_HZ:g} fps, at most {PROBE_TIMEOUT_S} s)", flush=True)
        rc, out = run(mode_bundle_cmd(args, mode, bpath, os.path.join(d, "runs")), timeout=180)
        if rc != 0 or not os.path.isfile(bpath):
            row = mode_row(mode, None, f"the {mode} bundle could not be made: {(out or '')[-300:]}")
        else:
            bundle = json.load(open(bpath, encoding="utf-8"))
            cmd = " ".join(f"'{c}'" for c in mode_probe_cmd(args, mode, bpath, bundle, vpath, d))
            rc, out = run(ros_command(args, f"cd '{REPO}' && {cmd} > '{os.path.join(d, 'probe.out')}' 2> '{os.path.join(d, 'probe.err')}'"),
                          timeout=PROBE_TIMEOUT_S + 60)
            v = None
            try:
                v = json.load(open(vpath, encoding="utf-8"))
            except (OSError, ValueError):
                pass
            err = open(os.path.join(d, "probe.err"), encoding="utf-8", errors="replace").read()[-300:] if os.path.isfile(os.path.join(d, "probe.err")) else out
            row = mode_row(mode, v, None if v else f"mode_probe exit {rc}: {err.strip()}")
            row["verdict_file"] = os.path.relpath(vpath, args.out_dir)
        rows.append(row)
        st = PASS if row["keeps_up"] else WARN
        kept = "-" if row["kept_up_frac"] is None else f"{100 * row['kept_up_frac']:.1f} %"
        rep.add(name, st, f"{row['verdict']}; {PRIMARY[mode]} latency p50 / p99 {_cell(row['primary_latency_ms'])} ms, kept up {kept}" + (f", GSC p50 / p99 {_cell(row['gsc_latency_ms'])} ms" if mode not in NO_GSC_MODES else "") +
                " (advisory: the flown mode is the run file's)", data=dict(row=row))
    table = mode_table(rows, args)
    rep.meta["mode_table"] = table
    print("\nDetector modes, timed here at %g fps (advisory; the mode that flies is the run file's / detector_mode:=):\n%s\n"
          % (TIMING_HZ, table["text"]), flush=True)
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drone", required=True, help="the drone this board is")
    ap.add_argument("--fc-dump", default=None, help="the FC dump the flight reads, when the drone has several (a folder under onboard/fc_config/DRONE/; "
                    "default: the run file's fc_dump: when it is this drone's run file, else the drone's only dump)")
    ap.add_argument("--laptop", action="store_true", help="dry mode: the drone's hardware checks (board name, camera, serial/FC) SKIP; the rest runs")
    ap.add_argument("--profile", default=None, help="the flight profile the replay runs with its own native_cuda (default course: the se3 flight "
                    "profile, RATE, camera planned 25 deg, its replay with bench stand-ins and its identity check needing the FC without its ANGLE range; "
                    "course_0185 is what 0185 flew, ANGLE, no stand-ins; with --run, the run file's profile)")
    ap.add_argument("--run", default=None, metavar="RUN_FILE", help="the planned run file that will fly (e.g. runs/planned/ml_gsc_course_tilt00_lap60.yaml, "
                    "the day-one first autonomous run): its profile is the profile above, and check 10 judges ITS planned tilt and table")
    ap.add_argument("--out-dir", default=None, help="where the report, the still, the replay's runs and log go (default: preflight_<drone>/ in the "
                    "checkout's runs dir of this machine: ~/preflight_day_one)")
    ap.add_argument("--json", default=None, help="the JSON report (default OUT_DIR/report.json)")
    ap.add_argument("--port", default="/dev/ttyTHS1")
    ap.add_argument("--baud", type=int, default=460800)
    ap.add_argument("--trt-root", default=None, help="a pip-layout TensorRT directory (a laptop's /opt/trt103); a Jetson needs none")
    ap.add_argument("--ros-setup", default="/opt/ros/humble/setup.bash")
    ap.add_argument("--ws-setup", default=None, help="the built workspace's install/setup.bash (default ros2_ws/install/setup.bash here)")
    ap.add_argument("--detector-mode", default=None, choices=sorted(MODE_NODES),
                    help="the detector mode the replay runs (default: --run's run file's launch: detector_mode, else ml_gsc, the drone's default, "
                         "probed with probe_strict:=true; v3_gsc / v3 / ml / v1pv2_gsc selectable; one that disagrees with --run's file is refused)")
    ap.add_argument("--skip-replay", action="store_true", help="checks 7-9 SKIP (no launch)")
    ap.add_argument("--advisory-probe", action="store_true", help="run the replay with probe_strict:=false so a failed probe does not stop the rest "
                    "(the day-one verdict is still FAIL)")
    ap.add_argument("--replay-timeout", type=int, default=600)
    ap.add_argument("--all-modes", action="store_true", help="also time EVERY detector mode (v3_gsc, ml_gsc, v3, ml, v1pv2_gsc) with mode_probe on this "
                    "machine at 30 fps, one after the other, and print one comparison table (report.json mode_table). Advisory: it never "
                    "changes the mode; the run file or detector_mode:= picks what flies")
    ap.add_argument("--probe-green-sms", type=int, default=0, metavar="N", help="--all-modes on a LAPTOP only: each probe's CUDA work in a "
                    "green context of N SMs (8: the Orin NX's count; mode_probe --gsc-green-sms). 0 (the default) on the Orin")
    args = ap.parse_args(argv)
    if args.run:
        try:
            rprof = run_file_dict(args).get("profile")
        except OSError as e:
            ap.error(f"--run {args.run}: unreadable ({e})")
        if not rprof:
            ap.error(f"--run {args.run}: the run file names no profile")
        if args.profile not in (None, rprof):
            ap.error(f"--run {args.run} builds on profile {rprof}, not --profile {args.profile}: give one of the two")
        args.profile = rprof
        # the run file's detector mode is the one the replay runs (2026-12-06: ml / v1pv2_gsc run files; before, --run's mode was the default's)
        rmode = str((run_file_dict(args).get("launch") or {}).get("detector_mode") or "").strip()
        if rmode and rmode not in MODE_NODES:
            ap.error(f"--run {args.run}: launch: detector_mode {rmode}: not one of {sorted(MODE_NODES)}")
        if rmode and args.detector_mode not in (None, rmode):
            ap.error(f"--run {args.run} runs detector_mode {rmode}, not --detector-mode {args.detector_mode}: give one of the two")
        args.detector_mode = args.detector_mode or rmode or None
        if args.fc_dump is None and run_file_dict(args).get("drone") == args.drone:      # another drone's file (drone:=): its dump is not ours
            args.fc_dump = run_file_dict(args).get("fc_dump")
    args.detector_mode = args.detector_mode or DEFAULT_DETECTOR_MODE
    args.profile = args.profile or "course"
    args.out_dir = os.path.abspath(args.out_dir or os.path.expanduser("~/preflight_day_one"))
    os.makedirs(args.out_dir, exist_ok=True)
    rep = Report(args.drone, args)
    rep.meta.update(profile=args.profile, run_file=args.run)
    print(f"preflight_day_one: drone {args.drone}, {'--laptop (dry)' if args.laptop else ('Jetson' if on_jetson() else 'not a Jetson')}, "
          f"repo {REPO}, out {args.out_dir}", flush=True)
    steps = [("identity", lambda: check_identity(rep, args)), ("models", lambda: check_models(rep, args)),
             ("engines", lambda: check_engines(rep, args)), ("cuda", lambda: check_cuda(rep, args)), ("camera", lambda: check_camera(rep, args)),
             ("programs", lambda: check_programs(rep, args))]
    results = {}
    for name, fn in steps:
        try:
            results[name] = fn()
        except Exception as e:   # noqa: BLE001 -- a broken check is a FAIL, never a crash that hides the rest
            rep.add(name, FAIL, f"the check itself failed: {e.__class__.__name__}: {e}")
    for name, fn in (("fc", lambda: check_fc(rep, args, results.get("identity"))), ("replay", lambda: check_replay(rep, args)),
                     ("tilt table", lambda: check_tilt_table(rep, args)), ("course", lambda: check_course(rep, args))) + ((("mode timing", lambda: check_all_modes(rep, args)),) if args.all_modes else ()):
        try:
            fn()
        except Exception as e:   # noqa: BLE001
            rep.add(name, FAIL, f"the check itself failed: {e.__class__.__name__}: {e}")
    counts = {s: sum(1 for c in rep.checks if c["status"] == s) for s in (PASS, WARN, SKIP, FAIL)}
    report = dict(meta=rep.meta, counts=counts, ok=not rep.failed(), checks=rep.checks)
    if "mode_table" in rep.meta:                         # --all-modes: the comparison table at the top level too (advisory)
        report["mode_table"] = rep.meta["mode_table"]
    out = args.json or os.path.join(args.out_dir, "report.json")
    json.dump(report, open(out, "w", encoding="utf-8"), indent=1)
    # --laptop skips the drone's hardware rows by design: its pass is the laptop's, never the board's (audit 2026-12-05)
    ok_words = ("LAPTOP-READY (the board is unchecked: run this on the drone without --laptop)" if args.laptop else
                "READY FOR DAY ONE")
    print(f"\npreflight_day_one: {counts[PASS]} PASS, {counts[WARN]} WARN, {counts[SKIP]} SKIP, {counts[FAIL]} FAIL -> "
          f"{ok_words if not rep.failed() else 'NOT READY: ' + ', '.join(c['name'] for c in rep.failed())}; report {out}")
    return 1 if rep.failed() else 0


if __name__ == "__main__":
    sys.exit(main())
