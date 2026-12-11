#!/usr/bin/env python3
"""Which camera frame a run's camera.mkv begins at (meta.json video.first_frame), for a run that has
no meta.json: measured on the pictures, never assumed.

    python3 tools/replay/first_frame_search.py gollum/0185_auto --out DIR             measure, report
    python3 tools/replay/first_frame_search.py frodo/0145_auto --out DIR --write      ... and write meta.json

The V1pV2 detector (tools/replay/v1pv2_frames.py, `--mode every`) is run once over every frame of
the file, indexed by FILE frame. The run's own sightings -- `csv/mapgate.csv` on a map run, else
`csv/gate.csv` (the single-gate hold) -- are stamped by t_cap, which is a camera_frame record's
stamp plus the run's cam_dt; so each flight sighting names its CAMERA frame cf. For a candidate
offset N, file frame cf - N must show the same sighting: the adapter's nearest published sighting
there. As in video_offset.py: the classical ring fit only (hsv+edges+solvepnp; `outer+edges` in
gate.csv), frames where the flight and the adapter each have exactly one, the elevation compared.
The score is a robust rms (1.4826 x the median absolute deviation, the median offset taken off: the
flight's sightings are re-tilted by its own pad pitch, the adapter's are not), over at least 50
frames; see score() for why not a plain rms.

Offsets: every multiple of 15 from -300 to 600 (the encoder's frame numbering has been
{0, 30, 60, ...}), then every frame within +-14 of the best. Accepted when the best is <= 0.05 deg
and every other offset scores >= 3x it. On 0185: 30, at 0.027 deg against 0.151 for the next best
(31) -- video_offset.py's replay-against-flight measure gave 30 too, 0.020 against 0.274
(docs/testing/replay.md). On acceptance `--write` runs `rebuild_meta.py RUN --first-frame N
--evidence "..." --write` (which refuses to replace a meta.json that is not empty).

cam_dt is not assumed either: it is read off the run, as the one offset t_cap - stamp that puts
every mapgate t_cap on a camera_frame stamp to the microsecond.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "tools"))

GRID = list(range(-300, 601, 15))
FINE = 14
ACCEPT_DEG = 0.05
RATIO = 3.0


METHOD = "hsv+edges+solvepnp"          # video_offset.py's: the classical ring fit, the most precise
GATE_CSV_METHOD = "outer+edges"        # the same fit as the single-gate hold names it (csv/gate.csv)
MIN_MATCHED = 50


def flight_sightings(run_dir):
    """(source file, [(t_cap, el_deg)]): the run's own METHOD sightings, one per t_cap (a frame
    with two is dropped, as video_offset.py drops them: the adapter has no gate identity)."""
    import collections
    for name, method in (("mapgate.csv", METHOD), ("gate.csv", GATE_CSV_METHOD)):
        p = os.path.join(run_dir, "csv", name)
        if not os.path.exists(p):
            continue
        per = collections.defaultdict(list)
        with open(p, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("method") != method:
                    continue
                try:
                    t, el = float(r["t_cap"]), float(r["el_deg"])
                except (KeyError, ValueError):
                    continue
                if math.isfinite(t) and math.isfinite(el):
                    per[t].append(el)
        out = [(t, v[0]) for t, v in sorted(per.items()) if len(v) == 1]
        if out:
            return name, out
    return None, []


def cam_dt_of(stamps, tcaps):
    """The run's cam_dt (s): the t_cap - stamp offset shared by the most sightings (to 1 us), and
    {t_cap: camera frame} for the sightings it places."""
    import bisect
    import collections
    fr = sorted(stamps.items(), key=lambda kv: kv[1])
    ts = [t for _, t in fr]
    votes = collections.Counter()
    for t in tcaps:
        i = bisect.bisect_right(ts, t)
        for j in (i - 2, i - 1, i, i + 1):         # cam_dt is a few tens of ms either way
            if 0 <= j < len(ts):
                votes[round(t - ts[j], 6)] += 1
    if not votes:
        return None, {}
    dt = votes.most_common(1)[0][0]
    place = {}
    for t in tcaps:
        i = bisect.bisect_left(ts, t - dt - 2e-6)
        if i < len(ts) and abs(ts[i] + dt - t) < 2e-6:
            place[t] = fr[i][0]
    return dt, place


def score(pub_by_k, flight, place, n):
    """(robust rms deg, matched, median deg) of offset n: the elevation of the frame's one METHOD
    sighting, flight against adapter, the median taken off (the flight's pad-pitch retilt is a
    constant). The rms is 1.4826 x the median absolute deviation: a frame where the flight's one
    ring fit and the adapter's are of DIFFERENT gates (no gate identity here) is a several-degree
    outlier that a plain rms lets dominate -- on 0185 at the right offset the plain rms is 0.262 deg
    with a median deviation of 0.018 deg and a p99 of 0.73."""
    d = []
    for t, el in flight:
        cf = place.get(t)
        if cf is None:
            continue
        c = pub_by_k.get(cf - n)
        if c is None or len(c) != 1:
            continue
        d.append(el - c[0])
    if len(d) < MIN_MATCHED:
        return math.inf, len(d), math.nan
    d.sort()
    med = d[len(d) // 2] if len(d) % 2 else 0.5 * (d[len(d) // 2 - 1] + d[len(d) // 2])
    a = sorted(abs(x - med) for x in d)
    mad = a[len(a) // 2] if len(a) % 2 else 0.5 * (a[len(a) // 2 - 1] + a[len(a) // 2])
    return 1.4826 * mad, len(d), med


def search(pub_by_k, flight, place):
    """{offset: (rms, matched, med_az, med_el)} over the grid and the fine pass round its best."""
    res = {n: score(pub_by_k, flight, place, n) for n in GRID}

    def best_of(r):
        ok = {n: v for n, v in r.items() if math.isfinite(v[0])}
        return min(ok, key=lambda n: ok[n][0]) if ok else None
    b = best_of(res)
    if b is not None:
        for n in range(b - FINE, b + FINE + 1):
            if n not in res:
                res[n] = score(pub_by_k, flight, place, n)
    scored = {n: v for n, v in res.items() if math.isfinite(v[0])}
    return res, scored


def verdict(scored):
    if not scored:
        return None, None, None, False
    order = sorted(scored, key=lambda n: scored[n][0])
    best = order[0]
    nxt = order[1] if len(order) > 1 else None
    b, x = scored[best][0], (scored[nxt][0] if nxt is not None else math.inf)
    return best, nxt, (b, x), bool(b <= ACCEPT_DEG and x >= RATIO * b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out", required=True, help="where the every-mode adapter output and the report go")
    ap.add_argument("--flightlogs")
    ap.add_argument("--reuse", action="store_true", help="read <out>/<run>.parquet if it is there")
    ap.add_argument("--write", action="store_true", help="on acceptance, rebuild_meta.py --write")
    ap.add_argument("--calib", help="calibration JSON (default: v1pv2_frames.calibration_for, by run number)")
    a = ap.parse_args()
    import v1pv2_frames as V
    run_dir = V.resolve_run(a.run, a.flightlogs)
    base = os.path.join(a.out, os.path.basename(run_dir))
    src, flight = flight_sightings(run_dir)
    if not flight:
        raise SystemExit(f"{run_dir}: no csv/mapgate.csv or csv/gate.csv sightings to measure against")
    if a.reuse and os.path.exists(base + ".parquet"):
        pa = V._pyarrow()
        t = pa.parquet.read_table(base + ".parquet", columns=["frame_id", "published", "method", "el_deg"])
        rows = t.to_pylist()
    else:
        # file frames as they are: first_frame 0 here is an index, not a claim (t_cap is unused)
        res = V.run(run_dir, a.out, mode="every", first_frame=0, write=True, quiet=True, calib=a.calib)
        rows = res["rows"]
    pub_by_k = {}
    for r in rows:
        if r["published"] and r["method"] == METHOD:
            pub_by_k.setdefault(r["frame_id"], []).append(r["el_deg"])
    stamps = V.camera_stamps(os.path.join(run_dir, "flight.aigplog"))
    dt, place = cam_dt_of(stamps, [f[0] for f in flight])
    res, scored = search(pub_by_k, flight, place)
    best, nxt, (b, x), ok = verdict(scored)
    rep = dict(run=run_dir, source=f"csv/{src}", sightings=len(flight), placed=len(place),
               cam_dt_ms=None if dt is None else round(dt * 1e3, 3), frames_with_published=len(pub_by_k),
               best=best, best_rms_deg=b, best_matched=scored[best][1] if best is not None else 0,
               next=nxt, next_rms_deg=x, accepted=ok,
               scores={str(n): dict(rms_deg=v[0], matched=v[1], mean_deg=v[2]) for n, v in sorted(res.items())})
    os.makedirs(a.out, exist_ok=True)
    with open(base + ".first_frame.json", "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1)
    print(f"{os.path.basename(run_dir)}: {src} {len(flight)} sightings ({len(place)} placed, cam_dt "
          f"{rep['cam_dt_ms']} ms); best offset {best}: {b:.3f} deg over {rep['best_matched']}; next {nxt}: "
          f"{x:.3f} deg -> {'ACCEPTED' if ok else 'not accepted'}")
    if ok and a.write:
        ev = (f"tools/replay/first_frame_search.py: the V1pV2 detector (v1pv2_frames.py --mode every) on every file "
              f"frame against the run's own csv/{src}, {rep['best_matched']} sightings: {b:.3f} deg rms at offset "
              f"{best}, next best {x:.3f} deg at {nxt} (offsets -300..600 step 15, then +-{FINE} round the best; "
              f"accepted at <= {ACCEPT_DEG} deg and >= {RATIO:g}x)")
        cmd = [sys.executable, os.path.join(HERE, "rebuild_meta.py"), run_dir, "--first-frame", str(best),
               "--evidence", ev, "--write"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print((r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else f"exit {r.returncode}")
        return r.returncode
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
