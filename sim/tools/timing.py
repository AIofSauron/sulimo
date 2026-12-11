# the loop's latency budget in a full-stack run, hop by hop, over COURSE, from the run's own records and rec_truth's:
#   the picture: the rendered pose's time (= t_cap; fixes.py checks it to the ms) to the hand-off to the detector
#   the detector's own time (det_ms), and the rest to the fusion: DDS, the frame queue, the wait for the control tick
#   the IMU: how old a sample is when the estimator stamps it (fc_imu's gyro laid on the plant's true body rates)
#   the estimate against the truth (the shift that best lays est's velocity on the truth's)
#   the control tick (cmd.csv) and the plant's publish (/sim/motors) periods: jitter
#   the rate loop: se3's commanded body rates (course.csv) to the plant's (the FC, the motors, the airframe)
#   timing.py B
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from simroot import root; HOME = root(); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json, sys
import numpy as np
import pandas as pd
B = sys.argv[1]
d = lambda n: pd.read_csv(f"{HOME}/runs/{B}/csv/{n}.csv")
cmd = d("cmd")
c = cmd[cmd.phase == "COURSE"]
t0, t1 = c.t_mono_s.iloc[0], c.t_mono_s.iloc[-1]
win = lambda x, t="t_mono_s": x[(x[t] >= t0) & (x[t] <= t1)]
tr = pd.read_csv(f"{HOME}/truth_{B}.csv")
truth, est = win(tr[tr.src == "truth"].sort_values("t"), "t"), win(tr[tr.src == "est"].sort_values("t"), "t")
mot = win(pd.read_csv(f"{HOME}/truth_{B}.motors.csv").sort_values("t"), "t")
q = lambda x: f"p50 {np.percentile(x, 50):6.1f}  p95 {np.percentile(x, 95):6.1f}  max {np.max(x):6.1f} ms"


def shift(ta, a, tb, b, lo=-0.05, hi=0.15):      # the delay s of b behind a: b(t) ~ a(t - s), 1 ms steps
    tq = np.arange(max(ta[0], tb[0]) + 0.2, min(ta[-1], tb[-1]) - 0.2, 0.002)
    ss = np.arange(lo, hi, 0.001)
    cost = [np.mean(np.abs(np.interp(tq, tb, b) - np.interp(tq - s, ta, a))) for s in ss]
    return ss[int(np.argmin(cost))] * 1000.0


cf = win(d("camera_frame"))
mg = win(d("mapgate"))
cam_dt = json.load(open(f"{HOME}/runs/{B}/bundle.json"))["vision"]["cam_dt_s"]
cap = cf.t_mono_s + cam_dt                           # the stamp less cam_dt: the rendered pose's time
hand = (cf.t_handoff_s - cap) * 1000.0
fused = (mg.t_mono_s - mg.t_cap) * 1000.0
print(f"{B} timing over COURSE ({t1 - t0:.0f} s), cam_dt {cam_dt * 1000:+.0f} ms")
print(f"  pose -> picture handed to the detector   {q(hand)}   ({len(cf)} frames, {len(cf) / (t1 - t0):.1f} Hz)")
try:                                                 # the camera stage's own record of each picture (stage_RUN.csv)
    st = win(pd.read_csv(f"{HOME}/stage_{B}.csv"), "t_out")
    print(f"    the pose sent -> Gazebo renders it      {q((st.t_render - st.t_truth) * 1000)}")
    print(f"    rendered -> at the relay               {q((st.t_arrive - st.t_render) * 1000)}")
    print(f"    at the relay -> out of the stage       {q((st.t_out - st.t_arrive) * 1000)}   (the stage's own work {q(st.ms)})")
    print(f"    pictures out of the stage              {len(st) / (t1 - t0):.1f} Hz")
except FileNotFoundError:
    pass
print(f"  the detector (det_ms)                  {q(mg.det_ms)}")
print(f"  pose -> fused (mapgate)                  {q(fused)}")
print(f"  the rest (DDS, queue, the tick's wait)   p50 {np.median(fused) - np.median(hand) - np.median(mg.det_ms):6.1f} ms (medians)")

imu = win(d("fc_imu"))
g = imu.gx.to_numpy() / 16.4                         # the board's x is FRD x
s_imu = shift(mot.t.to_numpy(), np.degrees(mot.wx.to_numpy()), imu.t_mono_s.to_numpy(), g)
print(f"  the IMU: the gyro's lag behind the plant {s_imu:6.0f} ms   (sample {np.median(np.diff(imu.t_mono_s)) * 1000:.1f} ms, "
      f"MSP round trip p50 {np.median(imu.t_mono_s - imu.t_sent) * 1000:.1f} ms)")
s_est = np.mean([shift(truth.t.to_numpy(), truth[k].to_numpy(), est.t.to_numpy(), est[k].to_numpy()) for k in ("vn", "ve")])
print(f"  the estimate's lag behind the truth      {s_est:6.0f} ms   (velocity, N and E)")

cr = win(d("course"))
s_rate = shift(cr.t_mono_s.to_numpy(), cr.wr_cmd.to_numpy(), mot.t.to_numpy(), mot.wx.to_numpy())
print(f"  se3's roll rate -> the plant's           {s_rate:6.0f} ms   (the tick, RC, the FC's rate loop, motors, airframe)")
print(f"  the control tick                         {q(np.diff(c.t_mono_s) * 1000)}")
print(f"  the plant's /sim/motors                  {q(np.diff(mot.t) * 1000)}")
