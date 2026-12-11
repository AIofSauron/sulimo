# Limits on the se3 course law

Every number that can cap, clip or end a `--course-law se3` flight, with what it is based on. At PQ1,
limits set by eye held the drone back or ended flights that were going fine
(`course_corridor_m` sat at 2.0 while every flight used 2.5; a 10 deg tilt cap; a 4.5 m/s speed cap).
**Anything marked *estimate* is a guess to revisit, at the latest on the day.** Branch
`controller-se3`, 2026-10-26. se3 has flown only in simulation.

## 1. Planning the trajectory (`native/control/traj/gen_traj`, offline)

These set how fast the reference is. The binding one decides the lap time: on the PQ1 course it is
**tilt** (both laps 61.2 s, peak 8.0 m/s).

| Limit | Value | Basis | If it binds |
|---|---|---|---|
| tilt (`--tilt-deg`) | 45 deg | *estimate*, inside Betaflight's 55 deg ANGLE limit | the lap is slower. **Binding on PQ1** |
| margin (`--margin`) | 15 % off every limit below | *estimate*: room for the feedback (Sun et al. 2022: DFBC degrades on infeasible references) | everything is 15 % slower than the limits allow |
| thrust max (`--c-max-g`) | 2.0 g | *estimate*: the thrust ceiling is not measured (prior 4-6 g) | slower in hard turns and climbs. Not binding on PQ1 (peak 1.46 g) |
| thrust min (`--c-min-g`) | 0.3 g | *estimate*: rotors well off idle | slower in dives. Not binding (min 0.69 g) |
| body rate (`--rate`) | 4 rad/s per axis | *estimate* | Not binding (peak 1.8) |
| speed (`--v-max`) | 12 m/s | *estimate*: a stand-in for the vision's speed limit, unmeasured | Not binding (peak 8.0) |
| drag (`--drag`) | 0.243 /s (x, y), 0 (z) | *measured*, Neel's fit of Gollum 0123-0185, unvalidated | a wrong value biases thrust and tilt |
| prop radius (`--radius`) | 0.27 m | *estimate*: 8" props on 0.18 m arms | the clearance check (passes: 0.478 m least) |
| floor (`--floor`) | 0.4 m | *estimate* | the clearance check |
| gate run-in (`keyframes.py --pass-m`) | 1.0 m either side of each opening, on its axis | *estimate* | longer = straighter, slower crossings |
| stop (`keyframes.py --stop-past-m`) | 2.0 m past the last gate | as `course_stop_past_m` flown | |

## 2. Tracking it (`native/control/traj/se3_tracker.hpp`, in flight)

| Limit | Value | Basis | If it binds |
|---|---|---|---|
| tilt cap on the command (`--course-se3-tilt-max-deg`) | 50 deg | *estimate*: above the planned 38 deg, bounds the feedback only | position corrections are cut short |
| integral saturation (`sigma`) | 2.5 on e_i (m), so the integral reaches ki x sigma = 1.25 m/s^2 horizontal, 2.5 vertical | Goodarzi (29): ki sigma must exceed the force error; the vertical 2.5 covers a 25 % thrust-map error, the horizontal 1.25 half that. *Measured* 2026-11-11: never at the clamp (horizontal 0.37-0.46, vertical 0.44-0.47; `diagnostics/2026-11-11_se3_tracking_error/README.md`) | a larger error leaves a standing offset |
| reference lead (`lead_s`) | 0.3 s ahead of the drone's place on the path | *estimate* (our choice, see CONTROL_PLAN) | a drone held back is not chased; too small and it is slow to start |
| projection window | 0.5 s back, 1.5 s ahead | *estimate* | a large estimate jump beyond it is not followed |
| min vertical thrust | 0.1 g | a guard against a free-fall command | |
| gains (`--course-se3-kp`, `-kv`, `-ki`, `-kr`, `-k-yaw`) | kp 10/10/12, kv 6/6/7, ki 0.5/0.5/1, kR 12, yaw 1 | *tuned* on the full simulator 2026-11-11 (`diagnostics/2026-11-11_se3_tracking_error/README.md`); the first estimates were kp 4/4/6, kv 3/3/4, kR 6. Untuned on the drone | kp 12/12/14, kR 14 oscillates and ends the flight unless the state prediction is on; with it kR 16 flew |
| attitude source (`att_source`) | `eskf` in `runs/gazebo_se3.yaml` and `runs/course.yaml` (the option's default is `fc`) | *measured*: Betaflight's roll and pitch are 2-4 deg off on the course, the ESKF's 0.1 +-0.15 deg | |
| thrust to throttle (`--course-se3-throttle`) | `fc`: Betaflight's throttle path from the dump, the motor's thrust ~ output^2 | the dump's min_check, thr_mid / thr_expo, thrust_linear, dynamic idle (`FcThrottlePath`); `square` gave 3 % too little thrust at 1.4 g, 14 % at 2 g | a dump that is not the FC's makes the map wrong |
| feedforward leads (`--course-se3-ff-lead-s`, `-yaw-s`, `-thrust-s`) | RATE 0.05 (ANGLE 0.25), heading 0.15, thrust 0.10 s | *measured* lags on the SITL (0028, 0030-0031) | |
| throttle range (`idle_throttle`, `max_throttle`) | 0.06 to 0.55 (`autonomy.yaml` defaults; the CLI's own default is 0.60) | flown values | 0.55 = 6.5 g with the square map: not binding (0052: 0.18 to 0.26) |
| throttle slew (`thr_slew`) | 0.3 per s (`autonomy.yaml`) | flown value. *Measured* on se3: binds on 0.3 % of course ticks, at most 0.1 s at a time (0050, 0052). 0 holds the throttle still; it does not turn the slew off | thrust lags the plan |
| state prediction (`--course-se3-predict-s`) | 0.03 s | the command's delay: se3's rate command to the plant's rate 24-31 ms in the sim ([Timing](../architecture/timing.md)); **unmeasured on the drone**. The state is carried that far forward, exactly (not to whole ticks), and tracked against the reference that far ahead | off, the gains above are at the edge: kR 14 oscillated |

## 3. Guards that end the flight (the sequencer, shared with pq1)

| Guard | Value | Basis | Note for se3 |
|---|---|---|---|
| speed cap (`--v-cap`) | se3: 1.5 x the table's peak (12 m/s on PQ1); pq1: 4.5 m/s | **changed for se3** (`--course-se3-v-cap-factor`): pq1's cap landed the first se3 flight | lands after 0.5 s above it |
| corridor (`--course-corridor-m`) | 4 m from the path | flown value (pq1) | **not checked which path it measures under se3** |
| geofence (`--fence-margin-m`) | the path's box +- 3 m | flown value | |
| no fixes (`--course-lost-land-s`) | nothing lands (0 since 2026-11-18, owner); a loud ERROR while no fix is accepted; 10 s was the flown value | owner rule | |
| course timeout, max flight | 600 s each | flown value | |

The full audit of every limit in the stack (item 6 of the owner's list) is not done; this page covers se3 only.
