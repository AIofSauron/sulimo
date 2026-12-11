#!/usr/bin/env python3
"""A Gazebo recording as a recorded run: the layout the replay tools read, so the sim's pictures
go through the same scripts as a real flight's.

    python3 -s tools/ros2/sim_run.py package --run RUNS/0002_auto --frames REC/frames \\
        --gz-pose REC/gz_pose.csv --scenario gate2
        -> <flightlogs>/gazebo/9001_sim_gate2/

The source is what a recorded Gazebo flight leaves: the logger node's run directory
(flight.aigplog with its camera_frame records, events.txt, meta.json, bundle.json), the relay's
pictures (image_source_node record_dir:=, f<frame>_sim<ns>_t<ns>.png, the distorted 1920 x 1080
sensor picture) and Gazebo's rendered pose (gz_pose_log.py). The package:

    flight.aigplog, events.txt, bundle.json   copied
    camera.mkv     the pictures as H.264 at the board's encoder settings (native/camera/
                   gst_camera.cpp: nvv4l2h264enc 8000 kb/s, an IDR every `fps` frames, SPS/PPS in
                   band; 0185's file: Constrained Baseline, level 4.0, yuv420p, tv range, no
                   B-frames, one reference, Matroska at 1/1000): libx264 baseline, -g 30
                   -keyint_min 30 -sc_threshold 0 -bf 0 -refs 1 -b:v 8M, each picture's PTS its
                   own session stamp less the first picture's (ffconcat durations)
    meta.json      the logger's, plus `video` (rebuild_meta.py's keys: frames, first_frame 0 --
                   the file begins at camera frame 0 --, t0_mono_s, bytes, preroll_frames,
                   errors), `drone` gollum, `calibration` (the file and its sha1), `args.cam_dt_ms`
                   (the bundle's), `sim` (the scenario, what it came from)
    csv/           onboard/export_aigplog.py's export of flight.aigplog
    gz_pose.csv    copied
    labels_sim_<scenario>.parquet, truth.csv   gt_corners.py on the pictures, from Gazebo's own
                   pose (--interp hold --clock sim; ros2.md "Which pose, in the closed loop")

NUMBERING: sim runs are numbered from 9001 up under gazebo/. The replay tools key Gollum's
calibration by run number (tools/replay/v1pv2_frames.py ARCHIVE_CALIB: runs up to 0169 flew the
archived fx 1280.079 file), and the sim renders the live one, so a sim run must never carry a
low number. The drone is named in meta.json, but v1pv2_frames.py takes it from the directory's
parent unless told: run it with `--drone gollum`.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(REPO, "tools"), os.path.join(REPO, "onboard")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FRAME_RE = re.compile(r"f(\d+)_sim(-?\d+)_t(-?\d+)\.png$")
FIRST_SIM_RUN = 9001
# native/camera/gst_camera.cpp DEFAULT_PIPELINE at the profile's 30 frames a second and 8000 kb/s
ENCODER = ["-c:v", "libx264", "-profile:v", "baseline", "-level", "4.0", "-pix_fmt", "yuv420p", "-color_range", "tv",
           "-b:v", "8000k", "-maxrate", "8000k", "-bufsize", "8000k", "-g", "30", "-keyint_min", "30",
           "-sc_threshold", "0", "-bf", "0", "-refs", "1", "-x264-params", "repeat-headers=1"]


def frames_of(d):
    """[(frame, sim_s, t_s, path)] sorted by frame."""
    out = []
    for p in glob.glob(os.path.join(d, "f*_sim*_t*.png")):
        m = FRAME_RE.search(os.path.basename(p))
        if m:
            out.append((int(m.group(1)), int(m.group(2)) * 1e-9, int(m.group(3)) * 1e-9, p))
    return sorted(out)


def camera_records(aigplog):
    from topic_log import iter_records
    out = {}
    for r in iter_records(aigplog, on_truncated="stop"):
        if r.get("type") == "data" and r["topic"] == "camera_frame":
            v = dict(zip(r["fields"], r["values"]))
            out[int(v["frame"])] = r["timestamp_ns"] / 1e9
    return out


def logging_started(events_txt):
    """The session time of `logging_started` (the arm's pre-roll start in the file's terms)."""
    try:
        for line in open(events_txt, encoding="utf-8"):
            parts = line.split()
            if len(parts) > 1 and parts[1] == "logging_started":
                return float(parts[0])
    except OSError:
        pass
    return None


def encode(frames, out_mkv, work, images=None):
    """The pictures as camera.mkv, each at its own stamp (PTS = t - t0, to the millisecond).

    ffmpeg 4.4 cannot give an image sequence per-frame timestamps finer than its image demuxer's
    1/25 s (the concat demuxer's `duration` lands on that grid), so the pictures are encoded as a
    raw H.264 stream (one access unit per picture: no B-frames, an AUD before each) and put into
    Matroska here, each block at its picture's stamp (write_mkv).

    `images`: an iterator of BGR pictures (1920 x 1080, one per entry of `frames`, in order) piped to
    ffmpeg as raw video instead of the PNGs (a whole run of composites never touches the disk)."""
    raw = os.path.join(work, "camera.h264")
    params = ENCODER[ENCODER.index("-x264-params") + 1] + ":aud=1"
    enc = ENCODER[:ENCODER.index("-x264-params")] + ["-x264-params", params]
    if images is None:
        seq = os.path.join(work, "seq")
        os.makedirs(seq)
        for i, (_f, _s, _t, p) in enumerate(frames):
            os.symlink(os.path.abspath(p), os.path.join(seq, f"{i:06d}.png"))
        cmd = ["ffmpeg", "-y", "-v", "error", "-framerate", "30", "-i", os.path.join(seq, "%06d.png"), *enc, "-f", "h264", raw]
        r = subprocess.run(cmd, capture_output=True, text=True)
        rc, err = r.returncode, r.stderr
    else:
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}",
               "-framerate", "30", "-i", "-", *enc, "-f", "h264", raw]
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        n = 0
        for img in images:
            if img.shape != (HEIGHT, WIDTH, 3):
                raise SystemExit(f"sim_run: picture {n} is {img.shape}, not ({HEIGHT}, {WIDTH}, 3)")
            pr.stdin.write(img.tobytes())
            n += 1
        pr.stdin.close()
        err = pr.stderr.read().decode(errors="replace")
        rc = pr.wait()
        if n != len(frames):
            raise SystemExit(f"sim_run: {n} pictures streamed for {len(frames)} frames")
    if rc != 0:
        raise SystemExit(f"sim_run: ffmpeg failed: {err[-2000:]}")
    with open(raw, "rb") as fh:
        aus = access_units(fh.read())
    if len(aus) != len(frames):
        raise SystemExit(f"sim_run: {len(aus)} access units for {len(frames)} pictures")
    t0 = frames[0][2]
    write_mkv(out_mkv, aus, [int(round((t - t0) * 1000.0)) for _f, _s, t, _p in frames], WIDTH, HEIGHT)


WIDTH, HEIGHT = 1920, 1080


def nal_units(data):
    """Annex B -> [NAL payloads] (start codes removed)."""
    starts, i = [], 0
    while True:
        j = data.find(b"\x00\x00\x01", i)
        if j < 0:
            break
        starts.append(j + 3)
        i = j + 3
    out = []
    for k, a in enumerate(starts):
        b = (starts[k + 1] - 3) if k + 1 < len(starts) else len(data)
        nal = data[a:b]
        if k + 1 < len(starts) and nal.endswith(b"\x00"):    # the next 4-byte start code's zero
            nal = nal[:-1]
        out.append(nal)
    return out


def access_units(data):
    """One list of NALs per picture: split before each access unit delimiter (type 9)."""
    aus = []
    for nal in nal_units(data):
        if nal[0] & 0x1F == 9 or not aus:
            aus.append([])
        aus[-1].append(nal)
    return aus


def _el(eid, payload):
    """An EBML element: id, an 8-byte size (always valid), the payload."""
    return eid + b"\x01" + len(payload).to_bytes(7, "big") + payload


def _uint(eid, v):
    return _el(eid, int(v).to_bytes(max(1, (int(v).bit_length() + 7) // 8), "big"))


def write_mkv(path, aus, pts_ms, width, height):
    """A minimal Matroska file: the EBML header, Info (1 ms timecodes), one AVC track (avcC from
    the first SPS/PPS), a Cluster per keyframe group, each picture one SimpleBlock at its PTS
    (length-prefixed NALs, SPS/PPS kept in band as the board's h264parse config-interval=-1 does).
    No Cues: the replay tools decode in order and never seek. (mkvmerge would do this from a
    timestamps file, but it is not in the toolchain the replays run on.)"""
    import struct
    sps = next(n for au in aus for n in au if n[0] & 0x1F == 7)
    pps = next(n for au in aus for n in au if n[0] & 0x1F == 8)
    avcc = (bytes([1, sps[1], sps[2], sps[3], 0xFF, 0xE1]) + len(sps).to_bytes(2, "big") + sps + b"\x01" +
            len(pps).to_bytes(2, "big") + pps)
    ebml = _el(b"\x1A\x45\xDF\xA3", _uint(b"\x42\x86", 1) + _uint(b"\x42\xF7", 1) + _uint(b"\x42\xF2", 4) +
               _uint(b"\x42\xF3", 8) + _el(b"\x42\x82", b"matroska") + _uint(b"\x42\x87", 4) + _uint(b"\x42\x85", 2))
    dur = float(pts_ms[-1] + (pts_ms[-1] - pts_ms[-2] if len(pts_ms) > 1 else 33))
    info = _el(b"\x15\x49\xA9\x66", _uint(b"\x2A\xD7\xB1", 1000000) + _el(b"\x4D\x80", b"aigp sim_run.py") +
               _el(b"\x57\x41", b"aigp sim_run.py") + _el(b"\x44\x89", struct.pack(">d", dur)))
    video = _el(b"\xE0", _uint(b"\xB0", width) + _uint(b"\xBA", height))
    track = _el(b"\xAE", _uint(b"\xD7", 1) + _uint(b"\x73\xC5", 1) + _uint(b"\x83", 1) + _uint(b"\x9C", 0) +
                _el(b"\x86", b"V_MPEG4/ISO/AVC") + _el(b"\x63\xA2", avcc) + video)
    tracks = _el(b"\x16\x54\xAE\x6B", track)
    with open(path, "wb") as fh:
        fh.write(ebml)
        fh.write(b"\x18\x53\x80\x67" + b"\x01\xFF\xFF\xFF\xFF\xFF\xFF\xFF")    # Segment, size unknown
        fh.write(info + tracks)
        cluster, base = [], None

        def flush():
            if cluster:
                fh.write(_el(b"\x1F\x43\xB6\x75", _uint(b"\xE7", base) + b"".join(cluster)))
        for au, t in zip(aus, pts_ms):
            key = any(n[0] & 0x1F == 5 for n in au)
            if base is None or key or t - base > 30000:
                flush()
                cluster, base = [], t
            data = b"".join(len(n).to_bytes(4, "big") + n for n in au if n[0] & 0x1F != 9)
            cluster.append(_el(b"\xA3", b"\x81" + struct.pack(">h", t - base) + bytes([0x80 if key else 0]) + data))
        flush()


def file_pts(mkv):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,flags",
                        "-of", "csv=p=0", mkv], capture_output=True, text=True, check=True)
    rows = [ln.split(",") for ln in r.stdout.split() if ln]
    return sorted(float(a) for a, *_ in rows)


def next_number(root):
    have = [int(m.group(1)) for n in os.listdir(root) if (m := re.match(r"(\d{4})_", n))] if os.path.isdir(root) else []
    return max([FIRST_SIM_RUN - 1] + have) + 1


def sha1(path):
    with open(path, "rb") as fh:
        return hashlib.sha1(fh.read()).hexdigest()


def package(a):
    import localcfg
    run = os.path.abspath(a.run)
    frames = frames_of(a.frames)
    if not frames:
        raise SystemExit(f"sim_run: no recorded pictures in {a.frames}")
    nums = [f for f, *_ in frames]
    if nums != list(range(nums[0], nums[0] + len(nums))) or nums[0] != 0:
        missing = sorted(set(range(nums[0], nums[-1] + 1)) - set(nums))[:10]
        raise SystemExit(f"sim_run: the pictures are not camera frames 0..N without a gap (first {nums[0]}, "
                         f"missing {missing}): camera.mkv's frame k must be camera frame k")
    root = os.path.join(os.path.expanduser(localcfg.flightlogs(a.flightlogs)), "gazebo")
    n = a.number or next_number(root)
    if n < FIRST_SIM_RUN:
        raise SystemExit(f"sim_run: a sim run is numbered {FIRST_SIM_RUN} or more (the module docstring says why)")
    dest = os.path.join(root, f"{n:04d}_sim_{a.scenario}")
    if os.path.exists(dest):
        raise SystemExit(f"sim_run: {dest} exists")
    os.makedirs(dest)
    for name in ("flight.aigplog", "events.txt", "bundle.json"):
        shutil.copy2(os.path.join(run, name), dest)
    with open(os.path.join(run, "bundle.json"), encoding="utf-8") as fh:
        bundle = json.load(fh)
    drone = bundle.get("drone") or "gollum"
    calib = os.path.join(REPO, "calibration", drone, "camera_intrinsics.json")

    work = os.path.join(dest, ".encode")
    os.makedirs(work)
    mkv = os.path.join(dest, "camera.mkv")
    encode(frames, mkv, work)
    shutil.rmtree(work)
    pts = file_pts(mkv)
    if len(pts) != len(frames):
        raise SystemExit(f"sim_run: camera.mkv holds {len(pts)} frames, {len(frames)} pictures went in")
    t0 = frames[0][2]
    worst = max(abs((t - t0) - p) for (_f, _s, t, _p), p in zip(frames, pts))
    stamps = camera_records(os.path.join(dest, "flight.aigplog"))
    agree = [abs(stamps[f] - t) for f, _s, t, _p in frames if f in stamps]
    t_log = logging_started(os.path.join(dest, "events.txt"))

    with open(os.path.join(run, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    meta["drone"] = drone
    meta["calibration"] = {"file": os.path.relpath(calib, REPO).replace(os.sep, "/"), "sha1": sha1(calib)}
    args = meta.get("args") if isinstance(meta.get("args"), dict) else {}
    args.update(drone=drone, cam_dt_ms=float(bundle["est"]["cam_dt_s"]) * 1e3)
    meta["args"] = args
    meta["video"] = {"frames": len(pts), "first_frame": 0, "errors": None, "bytes": os.path.getsize(mkv),
                     "t0_mono_s": t0, "preroll_frames": (sum(1 for f in frames if f[2] < t_log) if t_log is not None else None)}
    meta["sim"] = {"scenario": a.scenario, "source_run": run, "source_frames": os.path.abspath(a.frames),
                   "gz_pose": "gz_pose.csv" if a.gz_pose else None, "encoder": " ".join(ENCODER),
                   "pts_vs_stamp_max_ms": worst * 1e3,
                   "camera_frame_records": len(agree), "camera_frame_vs_name_max_us": (max(agree) * 1e6 if agree else None)}
    with open(os.path.join(dest, "meta.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, indent=1)

    import export_aigplog
    export_aigplog.main([os.path.join(dest, "flight.aigplog"), "--out", os.path.join(dest, "csv")])
    if a.gz_pose:
        shutil.copy2(a.gz_pose, os.path.join(dest, "gz_pose.csv"))
        import gt_corners
        gt_corners.main(["--truth", os.path.join(dest, "gz_pose.csv"), "--interp", "hold", "--frames", a.frames,
                         "--clock", "sim", "--scenario", a.scenario, "--out", dest, "--drone", drone,
                         "--session-id", os.path.basename(dest), "--face", a.face])
    print(f"sim_run: {dest}: {len(pts)} frames, PTS within {worst * 1e3:.3f} ms of the stamps, "
          f"{len(agree)} camera_frame records agree to {max(agree) * 1e6 if agree else float('nan'):.1f} us")
    return dest


# ---------------------------------------------------------------- a replay case ------
# The sim's FC is seqlib.fakes.FakeLink: what it answers to the requests the log does not carry
# (onboard/seqlib/fakes.py, MSP_BOXIDS / MSP_RC_TUNING / MSP_STATUS), as cases.yaml's `fc:` keys.
FAKE_FC = {"box_ids": [0, 1, 2, 50, 13],
           "rc_tuning": [55, 0, 75, 75, 70, 0, 54, 68, 114, 6, 0, 57, 55, 0, 0, 100, 206, 7, 206, 7, 206, 7, 0],
           "sensor_flags": 35, "pid_profile": 2}
# --profile gazebo refuses without --fake (aigp.registry.SIM_PROFILE_NAMES), and a replay is not a
# fake flight: the replay flies --profile course_0185 (0185's, which runs/gazebo.yaml mirrors) with the two keys of runs/gazebo.yaml that change
# what the sequence does on these inputs (no pad pitch in the sim: the mount IS the file's; the
# openings' centre as the hover height).
GAZEBO_OVER_COURSE = ["--camera-pitch", "file", "--hover-alt", "1.35"]
DROP_FLAGS = {"--fake": 0, "--runs-dir": 1, "--profile": 1}


def replay_case(dest):
    """The run.py replay case of a packaged sim run: cases.yaml's keys, from the run itself."""
    import csv
    import statistics
    with open(os.path.join(dest, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    argv, args, i = list(meta.get("argv") or []), [], 0
    while i < len(argv):
        if argv[i] in DROP_FLAGS:
            i += 1 + DROP_FLAGS[argv[i]]
            continue
        args.append(argv[i])
        i += 1
    if "--drone" not in args:
        args = ["--drone", meta.get("drone", "gollum")] + args
    det = []
    with open(os.path.join(dest, "csv", "assoc.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("det_ms"):
                det.append(float(r["det_ms"]))
    root = os.path.dirname(os.path.dirname(dest))
    return {"run": os.path.relpath(dest, root).replace(os.sep, "/"),
            "args": args[:2] + ["--profile", "course_0185"] + GAZEBO_OVER_COURSE + args[2:] + ["--native-cuda", "allow"],
            "fc": dict(FAKE_FC), "video": {"first_frame": int(meta["video"]["first_frame"])},
            # the detector's time per frame in the sim flight (its assoc topic's median det_ms);
            # the sim logs no `gate source` event, so the worker starts at once
            "detector": {"latency_ms": round(statistics.median(det), 1) if det else 23.0, "startup_ms": 0.0}}


def write_case(dest, name):
    """<dest>/replay_case.yaml: a cases.yaml holding this run as replay case `name`."""
    import yaml
    path = os.path.join(dest, "replay_case.yaml")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump({"replay": {name: replay_case(dest)}, "fake_common": [], "fake": {}}, fh, sort_keys=False)
    return path


def mirror(a, images=None):
    """A flown run re-shot in the sim (render_poses.py): the run's own log, events and CSVs, its
    meta.json with `video` rewritten for the sim's camera.mkv (the same first_frame: file frame k is
    camera frame k + first_frame, every frame present), the sim's labels; the replay case is the
    real run's (tools/replay/cases.yaml) with `run` pointed here -- the same FC inputs, the sim's
    pixels. `images` (programmatic): the pictures as an iterator in camera-frame order instead of
    a.frames/ (real_plate.py's composites)."""
    import localcfg
    import yaml
    real = os.path.abspath(a.real)
    with open(os.path.join(real, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    first, n = int(meta["video"]["first_frame"]), int(meta["video"]["frames"])
    import venue_measure
    recorded = camera_records(os.path.join(real, "flight.aigplog"))
    # a frame with no camera_frame record (0185: camera frames 30-49) is put on the frame interval;
    # the replay never feeds it
    stamps = venue_measure.fill_stamps(recorded, first, first + n)
    frames = []
    for cf in range(first, first + n):
        path = os.path.join(a.frames, f"{cf:06d}.png") if images is None else None
        if images is None and not os.path.exists(path):
            raise SystemExit(f"sim_run: camera frame {cf}: no picture "
                             "(camera.mkv's frame k must be camera frame k + first_frame, all of them)")
        frames.append((cf, None, stamps[cf], path))
    root = os.path.join(os.path.expanduser(localcfg.flightlogs(a.flightlogs)), "gazebo")
    num = a.number or next_number(root)
    dest = os.path.join(root, f"{num:04d}_sim_{a.scenario}")
    if os.path.exists(dest):
        raise SystemExit(f"sim_run: {dest} exists")
    os.makedirs(dest)
    for name in ("flight.aigplog", "events.txt"):
        shutil.copy2(os.path.join(real, name), dest)
    shutil.copytree(os.path.join(real, "csv"), os.path.join(dest, "csv"))
    work = os.path.join(dest, ".encode")
    os.makedirs(work)
    mkv = os.path.join(dest, "camera.mkv")
    encode(frames, mkv, work, images=images)
    shutil.rmtree(work)
    pts = file_pts(mkv)
    t0 = frames[0][2]
    worst = max(abs((t - t0) - q) for (_f, _s, t, _p), q in zip(frames, pts))
    meta["video"] = dict(meta["video"], frames=len(pts), bytes=os.path.getsize(mkv), t0_mono_s=t0, errors=None)
    meta["sim"] = {"scenario": a.scenario, "mirror_of": real,
                   "frames": os.path.abspath(a.frames) if images is None else getattr(a, "frames_note", "streamed"),
                   "encoder": " ".join(ENCODER), "pts_vs_stamp_max_ms": worst * 1e3,
                   "note": "the flight's log and CSVs are the REAL run's; only camera.mkv and the labels are the sim's"}
    with open(os.path.join(dest, "meta.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, indent=1)
    for extra in a.copy or []:
        shutil.copy2(extra, dest)
    with open(os.path.join(REPO, "tools", "replay", "cases.yaml"), encoding="utf-8") as fh:
        cases = yaml.safe_load(fh)
    rel = os.path.relpath(real, os.path.dirname(os.path.dirname(real))).replace(os.sep, "/")
    src = [(k, c) for k, c in cases["replay"].items() if c["run"] == rel]
    if src:
        name = "sim_" + os.path.basename(dest).split("_")[0]
        case = dict(src[0][1], run=os.path.relpath(dest, os.path.dirname(root)).replace(os.sep, "/"))
        with open(os.path.join(dest, "replay_case.yaml"), "w", encoding="utf-8", newline="\n") as fh:
            yaml.safe_dump({"replay": {name: case}, "fake_common": [], "fake": {}}, fh, sort_keys=False)
    print(f"sim_run: {dest}: {len(pts)} frames (camera frames {first}..{first + n - 1}), PTS within "
          f"{worst * 1e3:.3f} ms of the flight's camera_frame stamps" + (f"; replay case from {src[0][0]}" if src else ""))
    return dest


def replay(a):
    """run.py one replay, unchanged, on the sim run: its case file pointed at <run>/replay_case.yaml
    (tools/replay/cases.yaml lists the flown runs, not the sim's)."""
    import localcfg
    dest = a.run if os.path.isdir(a.run) else os.path.join(os.path.expanduser(localcfg.flightlogs(a.flightlogs)), a.run)
    dest = os.path.abspath(dest)
    name = "sim_" + os.path.basename(os.path.normpath(dest)).split("_")[0]
    cases = os.path.join(dest, "replay_case.yaml")
    if not os.path.exists(cases) or not a.keep_case:
        cases = write_case(dest, name)
    tree = os.path.abspath(a.tree or REPO)
    sys.path.insert(0, os.path.join(tree, "tools", "replay"))
    import run as replay_run
    replay_run.CASES = cases
    sys.argv = ["run.py", "one", "replay", name, "--out", a.out,
                "--flightlogs", os.path.dirname(os.path.dirname(dest))] + (["--frames-fed", a.frames_fed] if a.frames_fed else [])
    return replay_run.main()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay", help="run.py one replay on a packaged sim run (its own replay_case.yaml)")
    r.add_argument("run", help="the sim run directory, or gazebo/NNNN_sim_X under the recorded runs' root")
    r.add_argument("--out", required=True)
    r.add_argument("--flightlogs", default=None)
    r.add_argument("--tree", default=None, help="the PQ2 tree whose tools/replay/run.py flies it (default: this one)")
    r.add_argument("--frames-fed", default=None, help="run.py --frames-fed (a tree whose run.py has it)")
    r.add_argument("--keep-case", action="store_true", help="use the run's replay_case.yaml as it is (a mirror's)")
    m = sub.add_parser("mirror", help="a flown run re-shot in the sim (render_poses.py frames) as gazebo/NNNN_sim_X")
    m.add_argument("--real", required=True)
    m.add_argument("--frames", required=True, help="render_poses.py's frames/ (<camera frame>.png)")
    m.add_argument("--scenario", required=True)
    m.add_argument("--flightlogs", default=None)
    m.add_argument("--number", type=int, default=None)
    m.add_argument("--copy", nargs="*", help="more files into the run (the labels parquet, poses.csv)")
    p = sub.add_parser("package", help="a Gazebo recording as <flightlogs>/gazebo/NNNN_sim_<scenario>/")
    p.add_argument("--run", required=True, help="the logger node's run directory")
    p.add_argument("--frames", required=True, help="image_source_node record_dir:= pictures")
    p.add_argument("--gz-pose", default=None, help="gz_pose_log.py's CSV (the labels come from it)")
    p.add_argument("--scenario", required=True)
    p.add_argument("--flightlogs", default=None, help="the recorded runs' root (default: local.yaml's flightlogs:)")
    p.add_argument("--number", type=int, default=None)
    p.add_argument("--face", default="toward", help="gt_corners.py --face")
    a = ap.parse_args(argv)
    if a.cmd == "replay":
        return replay(a)
    if a.cmd == "mirror":
        mirror(a)
        return 0
    dest = package(a)
    write_case(dest, "sim_" + os.path.basename(dest).split("_")[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
