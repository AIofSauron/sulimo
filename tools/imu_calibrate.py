#!/usr/bin/env python3
"""IMU calibration from stationary sysid_logger runs: accelerometer bias and scale from
a six-orientation test, gyro bias, noise densities and bias instability (Allan
deviation) from a long static log.

    python3 tools/imu_calibrate.py ~/Documents/AI\\ Grand\\ Prix/flightlogs/bilbo/*cal_* --long ~/Documents/AI\\ Grand\\ Prix/flightlogs/bilbo/*static_level*
    python3 tools/imu_calibrate.py RUN [RUN ...] [--long RUN] [--json out.json]

Each RUN is a run directory. The IMU is read from csv/fc_imu.csv (what sync-drone.sh
DRONE pull exports), else from flight.aigplog, else from an old-style imu.csv. Every run is
checked for stillness first; a run that moved is reported and left out.

Six-orientation test: each run is classified by the axis that carries gravity and its
sign. For every axis with both an up and a down run, bias = (up + down) / 2 and
scale = (up - down) / (2 * ACC_1G). Axes without a pair still get a bias-free scale
estimate from |a| and an honest "no pair" note. Units follow Betaflight's MSP_RAW_IMU:
accel 512 counts per g, gyro 16.4 counts per deg/s (2000 deg/s range), METHOD 3.4.

The long log gives the gyro bias, the white-noise densities (angle random walk, velocity
random walk) from the Allan deviation at 1 s, and the bias instability from its minimum.
The Allan curve is computed out to a fifth of the run length: a 5 min run reaches 60 s,
which shows the floor of a typical MEMS gyro (it sits at 10 to 100 s); if the curve is
still falling at the last point, the floor is lower than the run can show.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "onboard"))

ACC_1G = 512.0              # counts per g, Betaflight MSP_RAW_IMU
GYRO_LSB_PER_DPS = 16.4     # counts per deg/s, 2000 deg/s range
G = 9.80665
AXES = ("x", "y", "z")
# Board frame (METHOD 3.4): x forward, y left, z up. Resting level puts +g on +z.
FACE = {("z", +1): "level (z up)", ("z", -1): "upside down", ("x", +1): "nose up",
        ("x", -1): "nose down", ("y", +1): "left side down", ("y", -1): "right side down"}


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_imu(run):
    """Return (t_s, acc[n,3], gyro[n,3]) in seconds and raw counts."""
    csv_path = os.path.join(run, "csv", "fc_imu.csv")
    log_path = os.path.join(run, "flight.aigplog")
    old_path = os.path.join(run, "imu.csv")
    if os.path.exists(csv_path):
        rows = list(csv.DictReader(open(csv_path, newline="")))
        t = np.array([float(r["t_mono_s"]) for r in rows])
    elif os.path.exists(log_path):
        from topic_log import iter_records
        rows, t = [], []
        for rec in iter_records(log_path, on_truncated="stop"):
            if rec["type"] == "data" and rec["topic"] == "fc_imu":
                rows.append(dict(zip(rec["fields"], rec["values"])))
                t.append(rec["timestamp_ns"] / 1e9)
        t = np.array(t)
    elif os.path.exists(old_path):
        rows = list(csv.DictReader(open(old_path, newline="")))
        t = np.array([float(r["t_mono_s"]) for r in rows])
    else:
        raise FileNotFoundError(f"{run}: no csv/fc_imu.csv, flight.aigplog or imu.csv")
    if not rows:
        raise ValueError(f"{run}: no IMU samples")
    acc = np.array([[float(r[f"acc_{a}"]) for a in AXES] for r in rows])
    gyro = np.array([[float(r[f"gyro_{a}"]) for a in AXES] for r in rows])
    return t, acc, gyro


# --------------------------------------------------------------------------------------
# Per-run statistics
# --------------------------------------------------------------------------------------
def still_stats(name, t, acc, gyro, trim_s, gyro_lsb, max_gyro_sd_dps, max_acc_sd_g):
    """Means and spreads after trimming the first trim_s seconds. Flags motion."""
    keep = t >= t[0] + trim_s
    if keep.sum() < 50:
        keep = np.ones_like(t, dtype=bool)
    t, acc, gyro = t[keep], acc[keep], gyro[keep]
    dur = t[-1] - t[0]
    rate = (len(t) - 1) / dur if dur > 0 else float("nan")
    a_mean, a_sd = acc.mean(0), acc.std(0)
    g_mean, g_sd = gyro.mean(0), gyro.std(0)
    still = bool((g_sd / gyro_lsb).max() <= max_gyro_sd_dps and (a_sd / ACC_1G).max() <= max_acc_sd_g)
    axis = int(np.argmax(np.abs(a_mean)))
    sign = 1 if a_mean[axis] > 0 else -1
    tilt = math.degrees(math.acos(min(1.0, abs(a_mean[axis]) / np.linalg.norm(a_mean))))
    return {
        "run": name, "samples": int(len(t)), "duration_s": round(float(dur), 1), "rate_hz": round(float(rate), 1),
        "acc_mean_counts": a_mean.round(2).tolist(), "acc_sd_counts": a_sd.round(2).tolist(),
        "acc_norm_g": round(float(np.linalg.norm(a_mean) / ACC_1G), 4),
        "gyro_mean_counts": g_mean.round(2).tolist(), "gyro_sd_counts": g_sd.round(2).tolist(),
        "gyro_bias_dps": (g_mean / gyro_lsb).round(3).tolist(),
        "still": still, "gravity_axis": AXES[axis], "gravity_sign": sign,
        "orientation": FACE[(AXES[axis], sign)], "tilt_from_axis_deg": round(tilt, 1),
    }


# --------------------------------------------------------------------------------------
# Six-orientation accelerometer fit
# --------------------------------------------------------------------------------------
def six_position(stats):
    """bias and scale per axis from up/down pairs; whatever pairs exist."""
    by_face = {}
    for s in stats:
        if not s["still"]:
            continue
        key = (s["gravity_axis"], s["gravity_sign"])
        # Keep the run closest to axis-aligned if an orientation was recorded twice.
        if key not in by_face or s["tilt_from_axis_deg"] < by_face[key]["tilt_from_axis_deg"]:
            by_face[key] = s
    out = {}
    for i, ax in enumerate(AXES):
        up, down = by_face.get((ax, +1)), by_face.get((ax, -1))
        entry = {"up_run": up and up["run"], "down_run": down and down["run"]}
        if up and down:
            a_up, a_dn = up["acc_mean_counts"][i], down["acc_mean_counts"][i]
            entry["bias_counts"] = round((a_up + a_dn) / 2, 2)
            entry["scale"] = round((a_up - a_dn) / (2 * ACC_1G), 5)
            entry["bias_mss"] = round((a_up + a_dn) / 2 / ACC_1G * G, 4)
            # Cross-axis biases from the two runs where this axis is horizontal are
            # folded into the other axes' estimates below; here note the mean of the
            # other components as a sanity value (should be near their biases).
        else:
            have = up or down
            if have:
                # |a| = 1 g gives a scale estimate that includes the bias; flag it.
                entry["scale_from_norm_only"] = round(abs(have["acc_mean_counts"][i]) / ACC_1G, 5)
                entry["note"] = "only one orientation on this axis; scale includes the bias"
            else:
                entry["note"] = "no run with gravity on this axis"
        out[ax] = entry
    # Bias of a horizontal axis is also visible in every run where it is horizontal:
    # average those readings as a cross-check (they should agree with the pair bias).
    for i, ax in enumerate(AXES):
        horiz = [s["acc_mean_counts"][i] for s in by_face.values() if s["gravity_axis"] != ax]
        if horiz:
            out[ax]["bias_counts_from_horizontal_runs"] = round(float(np.mean(horiz)), 2)
            out[ax]["horizontal_runs"] = len(horiz)
    return out, sorted(by_face)


# --------------------------------------------------------------------------------------
# Allan deviation
# --------------------------------------------------------------------------------------
def allan_deviation(x, dt, taus):
    """Overlapping Allan deviation of a rate signal x sampled every dt, at cluster times taus."""
    x = np.asarray(x, dtype=float)
    theta = np.concatenate([[0.0], np.cumsum(x) * dt])
    n = len(x)
    out = []
    for tau in taus:
        m = int(round(tau / dt))
        if m < 1 or 2 * m >= n:
            out.append(float("nan"))
            continue
        d = theta[2 * m:] - 2 * theta[m:-m] + theta[:-2 * m]
        out.append(math.sqrt(np.mean(d ** 2) / (2 * tau * tau)))
    return np.array(out)


def long_static(name, t, acc, gyro, gyro_lsb, trim_s):
    keep = t >= t[0] + trim_s
    t, acc, gyro = t[keep], acc[keep], gyro[keep]
    dur = t[-1] - t[0]
    dt = dur / (len(t) - 1)
    gy_dps = gyro / gyro_lsb
    ac_mss = acc / ACC_1G * G
    taus = [tau for tau in [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500] if tau >= 2 * dt and tau <= dur / 5]
    res = {"run": name, "duration_s": round(float(dur), 1), "rate_hz": round(1 / dt, 1), "taus_s": taus, "gyro": {}, "accel": {}}
    for i, ax in enumerate(AXES):
        g = gy_dps[:, i] - gy_dps[:, i].mean()
        ad = allan_deviation(g, dt, taus)
        one = np.interp(1.0, taus, ad) if taus and min(taus) <= 1 <= max(taus) else float("nan")
        j = int(np.nanargmin(ad)) if np.isfinite(ad).any() else None
        res["gyro"][ax] = {
            "bias_dps": round(float(gy_dps[:, i].mean()), 4),
            "sd_dps": round(float(gy_dps[:, i].std()), 4),
            "noise_density_dps_per_sqrt_hz": round(float(gy_dps[:, i].std() * math.sqrt(dt)), 5),
            "allan_dev_dps": [None if not np.isfinite(v) else round(float(v), 5) for v in ad],
            "arw_dps_sqrt_hz": None if not np.isfinite(one) else round(float(one), 5),
            "bias_instability_dps": None if j is None else round(float(ad[j]), 5),
            "bias_instability_tau_s": None if j is None else taus[j],
            "drift_dps_over_run": round(float(np.polyfit(t - t[0], gy_dps[:, i], 1)[0] * dur), 4),
        }
        a = ac_mss[:, i] - ac_mss[:, i].mean()
        ad = allan_deviation(a, dt, taus)
        one = np.interp(1.0, taus, ad) if taus and min(taus) <= 1 <= max(taus) else float("nan")
        j = int(np.nanargmin(ad)) if np.isfinite(ad).any() else None
        res["accel"][ax] = {
            "mean_mss": round(float(ac_mss[:, i].mean()), 4),
            "sd_mss": round(float(ac_mss[:, i].std()), 4),
            "noise_density_mss_per_sqrt_hz": round(float(ac_mss[:, i].std() * math.sqrt(dt)), 5),
            "allan_dev_mss": [None if not np.isfinite(v) else round(float(v), 5) for v in ad],
            "vrw_mss_sqrt_hz": None if not np.isfinite(one) else round(float(one), 5),
            "bias_instability_mss": None if j is None else round(float(ad[j]), 5),
            "bias_instability_tau_s": None if j is None else taus[j],
        }
    return res


# --------------------------------------------------------------------------------------
def main(argv=None):
    global ACC_1G
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="stationary run directories (the six orientations)")
    ap.add_argument("--long", help="the long level static run for noise and drift")
    ap.add_argument("--trim-s", type=float, default=5.0, help="drop the first seconds of every run (default 5)")
    ap.add_argument("--acc-1g", type=float, default=ACC_1G)
    ap.add_argument("--gyro-counts-per-dps", type=float, default=GYRO_LSB_PER_DPS)
    ap.add_argument("--max-gyro-sd-dps", type=float, default=1.0, help="stillness gate on gyro spread (default 1 deg/s)")
    ap.add_argument("--max-acc-sd-g", type=float, default=0.02, help="stillness gate on accel spread (default 0.02 g)")
    ap.add_argument("--json", help="write everything to this file")
    a = ap.parse_args(argv)
    ACC_1G = a.acc_1g
    if not a.runs and not a.long:
        ap.error("give run directories and/or --long RUN")

    report = {"acc_1g": ACC_1G, "gyro_counts_per_dps": a.gyro_counts_per_dps, "runs": [], "six_position": None, "long_static": None}
    stats = []
    for run in a.runs:
        run = run.rstrip("/")
        try:
            t, acc, gyro = load_imu(run)
        except (FileNotFoundError, ValueError) as exc:
            print(f"skip: {exc}", file=sys.stderr)
            continue
        s = still_stats(os.path.basename(run), t, acc, gyro, a.trim_s, a.gyro_counts_per_dps, a.max_gyro_sd_dps, a.max_acc_sd_g)
        stats.append(s)
    report["runs"] = stats

    if stats:
        print("Stationary runs")
        print(f"{'run':34} {'s':>6} {'Hz':>5} {'orientation':17} {'tilt':>5} {'|a| g':>7} {'acc mean counts':>24} {'gyro bias deg/s':>22} still")
        for s in stats:
            print(f"{s['run'][:34]:34} {s['duration_s']:6.1f} {s['rate_hz']:5.1f} {s['orientation']:17} {s['tilt_from_axis_deg']:5.1f} "
                  f"{s['acc_norm_g']:7.4f} {str([round(v) for v in s['acc_mean_counts']]):>24} "
                  f"{str(s['gyro_bias_dps']):>22} {'yes' if s['still'] else 'NO (moved)'}")
        six, faces = six_position(stats)
        report["six_position"] = six
        missing = [FACE[k] for k in FACE if k not in faces]
        print(f"\nSix-orientation accelerometer fit ({len(faces)} of 6 orientations" + (f"; missing: {', '.join(missing)}" if missing else "") + ")")
        for ax in AXES:
            e = six[ax]
            if "scale" in e:
                print(f"  {ax}: bias {e['bias_counts']:+7.2f} counts ({e['bias_mss']:+.4f} m/s^2)   scale {e['scale']:.5f}"
                      f"   [up {e['up_run']}, down {e['down_run']}]")
            else:
                print(f"  {ax}: {e.get('note')}" + (f" (|a| scale {e['scale_from_norm_only']:.5f})" if "scale_from_norm_only" in e else ""))
            if "bias_counts_from_horizontal_runs" in e:
                print(f"     cross-check: this axis reads {e['bias_counts_from_horizontal_runs']:+.2f} counts averaged over "
                      f"{e['horizontal_runs']} run(s) where it was horizontal")
        scales = [six[ax].get("scale") for ax in AXES]
        if all(v is not None for v in scales):
            print("  autonomy.yaml accel_scale (1 / scale, the gain the filter multiplies by): ["
                  + ", ".join(f"{1.0 / v:.5f}" for v in scales) + "]")
        gb = np.array([s["gyro_bias_dps"] for s in stats if s["still"]])
        if len(gb):
            print(f"\nGyro bias across still runs (deg/s): mean {gb.mean(0).round(3).tolist()}, spread {gb.std(0).round(3).tolist()}")

    if a.long:
        run = a.long.rstrip("/")
        t, acc, gyro = load_imu(run)
        res = long_static(os.path.basename(run), t, acc, gyro, a.gyro_counts_per_dps, a.trim_s)
        report["long_static"] = res
        print(f"\nLong static run {res['run']}: {res['duration_s']} s at {res['rate_hz']} Hz")
        print("  gyro   bias deg/s   sd deg/s   ARW deg/s/sqrt(Hz)   bias instability deg/s @ tau s   drift over run deg/s")
        for ax in AXES:
            g = res["gyro"][ax]
            print(f"    {ax}   {g['bias_dps']:+9.4f}   {g['sd_dps']:8.4f}   {g['arw_dps_sqrt_hz']!s:>18}   "
                  f"{g['bias_instability_dps']!s:>10} @ {g['bias_instability_tau_s']!s:>5}   {g['drift_dps_over_run']:+.4f}")
        print("  accel  mean m/s^2   sd m/s^2   VRW m/s^2/sqrt(Hz)   bias instability m/s^2 @ tau s")
        for ax in AXES:
            c = res["accel"][ax]
            print(f"    {ax}   {c['mean_mss']:+9.4f}   {c['sd_mss']:8.4f}   {c['vrw_mss_sqrt_hz']!s:>18}   "
                  f"{c['bias_instability_mss']!s:>10} @ {c['bias_instability_tau_s']!s:>5}")
        print("  Allan deviation, gyro deg/s (rows x,y,z) at tau s " + str(res["taus_s"]))
        for ax in AXES:
            print(f"    {ax} " + " ".join("   nan" if v is None else f"{v:6.4f}" for v in res["gyro"][ax]["allan_dev_dps"]))
        last_falling = [ax for ax in AXES if res["gyro"][ax]["bias_instability_tau_s"] == res["taus_s"][-1]]
        print("  Read: the 1 s value is the white-noise density (ARW/VRW); the minimum is the bias instability."
              + (f" Gyro {','.join(last_falling)} still falling at the last tau: the floor is below what this run length shows."
                 if last_falling else ""))

    if a.json:
        with open(a.json, "w") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
