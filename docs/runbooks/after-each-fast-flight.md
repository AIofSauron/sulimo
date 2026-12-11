# After each fast flight: is the plant still right?

The simulator's plant is extrapolated at high speed (the real flights it was fitted on stay under about 4 m/s). On site, after every
fast flight, one command compares that flight's dynamics with the plant file and says whether the flight covered enough to refit from.
It is **read-only**: it never edits `tools/ros2/plant/gollum_plant.yaml`, the simulator or any default. Refitting stays the team's step.

```
python3 tools/sysid/plant_compare.py ~/flightlogs/gollum/0210_auto --out ~/plant_compare_0210
python3 tools/sysid/plant_compare.py RUN_A RUN_B RUN_C --out ~/plant_compare_day1     # each one, then pooled
```

A run folder holds `flight.aigplog` (+ `meta.json`, `events.txt`); a missing `csv/` is exported to a scratch folder and deleted. It needs
numpy, scipy, pandas and matplotlib (no OpenCV, no GPU, no board). Flags: `--plant FILE`, `--mode angle|rate` (default: read from the
log), `--drag-speed 6` (the speed the drag is asked above), `--target-speed 10` and `--target-tilt 30` (what the refit must cover),
`--no-plot`, `--json FILE`.

## What it prints

1. **Coverage** (read first): airborne seconds, peak and p95 speed, seconds per speed bin, peak tilt, hard accelerate / brake / turn
   segments, throttle and battery-voltage range, a verdict per model (ENOUGH / PARTIAL / NOT ENOUGH), and a `MISSING:` list in plain
   words ("no data above 3.6 m/s", "no braking above 5 m/s", "battery voltage only 22.9-23.8 V"). Fly what is missing and run it again.
2. **Plant vs flight**, each with a block-bootstrap sd and a flag (`OFF`: more than 2 sd and more than 5 % from the plant file):
   drag `d` above 6 m/s (or the highest speed that has data, said), the thrust scale `k` (1.000 = the plant's thrust is right; the
   equivalent `ct0` is printed), the hover throttle at 23.2 V, the pack's series resistance, and the stick-to-attitude dead time and lag
   against the sim's (0.08 s and 0.16 s). Inertia and yaw torque are not testable from a log and are not printed.
3. A table of the thrust residual by tilt and throttle, and a 1 s velocity replay error by speed.
4. One PNG sheet per log (8 panels of 400x300 px): force vs speed, replay error, thrust flight vs plant, thrust residual vs tilt, pack
   voltage, attitude loop, seconds by speed, seconds by tilt.

## How it replays

The flight's throttle goes through the simulator's Betaflight chain (`tools/sysid/plant.py` `motor_output` on the newest dump in
`onboard/fc_config/`), then the plant's rotor, motor and drag equations (a port of `native/sim/rotor.cpp`, `motor.cpp`, `aero.cpp`;
`test_plant_compare.py` pins it to the C++ to 9 digits) at the **logged** voltage, velocity and attitude. It is one step ahead from the
logged state, not a free-running simulation; the attitude loop is Betaflight's, so it is read as dead time and lag, not predicted.

Caveats the output repeats where they apply: a log without a velocity (a piloted run with no vision replay: [Piloted plant flight](piloted-plant-flight.md) makes one) has no drag and no speed
coverage; a log without a battery record uses an assumed 23.2 V (`--assume-v`), so its thrust scale is uncertain; another drone's log
(Frodo) against Gollum's plant file shows airframe differences, not plant errors; the pool-noodle landing gear (Gollum 0105-0135) needs
about 18 % more thrust than the finals build the plant file describes, and reads as `k` near 0.84. The sd is statistical only; a
hover-only flight gives a small sd on `k` that is floored at 0.02 for the flag.

## Then, the team's refit

When the verdicts say ENOUGH, refit with the existing tools (`tools/sysid/fit_drag`, `fit_hover`, `fit_attitude`, `fit_gollum_plant.py`;
[Calibrate a drone](calibrate-a-drone.md)), put the numbers in the plant file by hand, and regenerate the tilt tables
(`tools/traj/make_tilt_tables.py`; the committed tables used drag 0.243, the plant file says 0.255). Run `plant_compare.py` on the same
flight against the new file to see the mismatch close.
