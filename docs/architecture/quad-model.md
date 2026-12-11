# The generic quadrotor model

A textbook quadrotor, an 8-inch one, and the course spline timed for it: how fast such a drone
could fly the path, what that asks of its rotors, and the flight in Gazebo. Added 2026-10-08 on
the branch `simulator`. It is a tool beside the stack, not part of it: nothing here flies a
drone, and the stack's simulator (`native/sim/quad_plant`, [The ROS 2 graph](ros2.md)) is
unchanged.

What it is for: a model whose parameters are physical (mass, inertia, the prop's coefficients,
the rotors' range), so that fitting Gollum's logs later replaces numbers in a file and not the
model, and so the spline can be judged against a drone's limits now rather than against the
course law's flown cruise of 1.5 m/s.

## Where it lives

| File | What |
|---|---|
| `tools/quad/model.py` | the model: rigid body, four rotors, first-order motors, drag; RK4 |
| `tools/quad/quad8.yaml` | a generic 8-inch quad: every value marked `[data]`, `[sim]` or `[estimate]` |
| `tools/quad/timing.py` | the course spline timed for a model: the fastest profile within its limits, then every state and rotor speed (differential flatness) |
| `tools/quad/control.py` | the geometric tracking controller (Lee et al.) that flies the model along the timed path |
| `tools/quad/handoff.py` | the stack's `handoff` yaw law run along the timed path, on the stack's fake vision or the camera's picture (`fly.py fit --yaw handoff`) |
| `tools/quad/camera.py` | the drone's camera: a drone's calibrated pinhole tilted up on its mount, and each crossing's gate in its picture on the approach |
| `tools/quad/line.py` | a faster line: the knots moved where the stack lets them move (CMA-ES on the timed path, optionally holding the camera's view), written as a knots file `fly.py --knots` flies |
| `tools/quad/line50.json`, `line55c35.json`, `line60c45.json` | the lines it found: 50 deg (camera 25 up), 55 deg with the camera 35 up, 60 deg with it 45 up |
| `tools/quad/fly.py` | `fit`: time, fly, check, plot; `sweep`: the time against the tilt limit and the gates in the picture against the camera's tilt; `gazebo`: the flight in Gazebo |
| `tools/quad/gz_show.py` | the Gazebo world (the stack's, plus the show's cameras) and the recording |
| `tools/quad/test_quad.py` | the tests (pytest, ~15 s) |

## The model

The one RotorS (Furrer et al. 2016), RotorPy (Folk et al. 2023) and Flightmare (Song et al.
2021) integrate, cut to its simplest form. NED world, FRD body, as the stack:

```
p' = v
v' = g e3 - (T / m) R e3 - R D R^T v - c_q |v| v          thrust along body -z
q' = q (x) (0, w) / 2
J w' = tau - w x J w
f_i = k_f W_i^2,   reaction torque s_i k_m W_i^2 about body z
W_i' = (clip(W_cmd_i, W_min, W_max) - W_i) / tau_m        each rotor, first order
```

`D = diag(d_x, d_y, d_z)` is the rotors' drag, linear in the body frame (Faessler, Franchi and
Scaramuzza 2018); `c_q |v| v` the body's parasitic drag (RotorPy's). The rotors are a QUADX
numbered as `quad_plant` numbers them (FR, RR, RL, FL; FR and RL turn counter-clockwise seen from
above). `k_f` and `k_m` come from the prop's static coefficients:
`k_f = C_T rho D^4 / (4 pi^2)`, `k_m = C_P rho D^5 / (8 pi^3)`.

Not modelled, on purpose: blade flapping, the rotors' gyroscopic torque, the thrust lost in a
climb or in forward flight, ground effect (there is no ground: it starts and ends in the air),
the battery, an FC. Each is one term in `deriv()` when the logs say it matters.

### The 8-inch quad (`quad8.yaml`)

| Value | | Source |
|---|---|---|
| prop | 8 x 4, `C_T` 0.098, `C_P` 0.040 | **data**: UIUC Propeller Data Site vol. 1, APC Thin Electric 8x4, static, 6989 RPM |
| `k_f` | 5.18e-6 N/(rad/s)^2 | from the prop |
| `k_m / k_f` | 0.0132 m | from the prop (RotorS and PX4's x500 use 0.016) |
| mass | 1.30 kg | **estimate**: lumped, a generic 8-inch 6S build with a companion computer (the file lists the parts) |
| arm | 0.175 m | **estimate**: a 350 mm wheelbase |
| inertia | 0.0065, 0.0065, 0.0120 kg m^2 | **estimate**: the same lumped model |
| rotor range | 160-1600 rad/s | **estimate**: 13.3 N a rotor at the top, thrust/weight 4.16; the hover at 784 rad/s |
| `tau_m` | 0.03 s | **estimate**: between RotorS's 0.0125 / 0.025 and the stack's own fit of throttle to thrust (`MODEL_TAU_A` 0.05) |
| `D` | 0.19, 0.19, 0 /s | **sim**: RotorS / PX4's `rotorDragCoefficient` 8.06e-5 at this model's hover rotor speed |
| `c_q` | 0.0094 /m | **estimate**: 0.5 rho Cd A / m, Cd A 0.02 m^2. The stack's V5 model, fitted on our flights, has 0.0493 for the horizontal plane |

## The spline, timed for the model (`timing.py`)

The path stays `course_path.CoursePath` (the hover approach from (0, 0, -hover_alt) joined onto
the race spline): only its timing is chosen. It is the phase-plane method (Bobrow et al. 1985,
Shin and McKay 1985; TOPP-RA, Pham and Pham 2018 for the same thing on robot arms), with the
quadrotor's limits mapped onto the path by differential flatness (Mellinger and Kumar 2011):

1. **Flatness.** At station `s`, speed squared `x` and `s'' = u`, the thrust per unit mass is
   `f = u p'(s) + x p''(s) - g + drag`, linear in `u`.
2. **Limits.** `|f|` at most 75 % of the rotors' ceiling (the rest is the attitude loop's); `f`
   within 50 deg of vertical (the target, [The target: 50 deg](#the-target-50-deg); 55 until
   2026-10-13, the ANGLE mode `level_limit` our FCs fly with); `f`'s upward part at least
   0.25 g. Each `(s, x)` leaves an interval of `u`, in closed form. Caps on the speed alone:
   20 m/s; the body rate the path's own curvature rate asks for (`v^3 |p'''|` at most
   800 deg/s x g, 400 until 2026-10-13); a jerk-limited start and stop (30 m/s^3).
3. **Profile.** The maximum-velocity curve, then a forward pass (accelerate as hard as allowed)
   and a backward pass (brake as hard as allowed): the fastest profile, bang-bang.
4. **Smoothing.** Eroded, then averaged twice, over 0.2 s at the local speed (0.3 until
   2026-10-13), and held under the bang-bang profile: never faster than it anywhere. Then the two
   passes again, under the smoothed speed (`repass`, since 2026-10-13): holding the speed under the
   bang-bang profile does not hold its rate of change within the limits, and 6 % of the stations
   broke them (12 % on [the faster line](#a-faster-line-linepy)), up to 53-57 deg of tilt. The
   passes only slow it, by 0.02-0.07 s on the course.
5. **Sampling.** On a 1 kHz clock with a second of hover at each end, the position low-passed both
   ways at 3 Hz; then the attitude, the body rates and their rates, the torques and the four
   rotor speeds through the mixer: within the rotors' range, the model can fly it. The low-pass
   is a Gaussian (half its gain at 3 Hz; a 4th-order Butterworth run both ways until 2026-10-13,
   `--lowpass butter`): a kernel nowhere negative makes each low-passed thrust a weighted mean of
   the profile's, and the limits are convex sets (the ball, the floor's half-space, the tilt's
   cone), so it keeps them. The Butterworth's overshoot did not: 2-4 deg over the tilt limit. With
   both, the flown tilt at 50 deg peaks at 50.5-50.6 (54.2 before, 57.0 on the faster line).

Three things had to be found the hard way, each visible in the first timing's rotor speeds
(0-6870 rad/s against a range of 160-1600):

- **The spline is only C2.** Its curvature rate steps at every knot (and at every cell of the
  7 cm arc-length table it is sampled into), which at 12 m/s asks the body rate to step: an
  infinite torque. The 3 Hz low-pass turns each step into a transition and moves the trajectory
  at most 0.5 cm off the spline (reported by every run).
- **A fixed smoothing distance** is too short at speed (2 m is 0.17 s at 12 m/s); the window is a
  time at the local speed.
- **Mellinger and Kumar's yaw construction** (body x as close to a world heading as the thrust
  axis allows) turns the body about its own z whenever the thrust axis moves at a large tilt.
  A quadrotor's yaw torque is its weakest (`k_m / k_f` 0.013 m): at the top of the climb to gate
  9t it asked for 0.10 N m of yaw at 7.6 m/s^2 of thrust, and two rotors went to zero. The
  attitude now turns the thrust axis by the shortest rotation and pulls the heading toward the
  path's at no more than 120 deg/s; the controller takes the reference's body x as its `b1d`.

## The handoff yaw (`handoff.py`, `--yaw handoff`)

The heading above is the path's own. `--yaw handoff` gives the nose to the law the stack flies
(`--course-yaw handoff`, `aigp/traj/yaw.py`'s `HandoffYaw`): the gate ahead until its fixes stop
for 0.5 s within 1 m of its plane, then the next, the reference slewed by `YawReference`. The
classes are the stack's own, stepped at the control loop's 50 Hz on the path's `CourseProgress`
(the map's 23 crossings). In place of the camera and the map fusion: the stack's fake vision
(`seqlib.fakes.FakeMapGateSource`, `sim_node vision:=map`): every opening within 25 m and 35 deg
of the nose and 0.3 m ahead, 30 times a second, from the true pose, each an accepted fix. It
runs forward in time once, because what is seen depends on where the nose has been put; the
heading then reaches the attitude low-passed at 1.5 Hz with its rate fed forward.

At the stack's 45 deg/s the nose cannot keep up with this trajectory: the stack flies 1.5 m/s,
this one 6.2 m/s and a gate every 1.9 s, many of them 90-180 deg from the last. Over the whole
course (2026-10-08):

| `--yaw-dps` | `--thrust-min` | time | the nose off its gate (median) | its gate in the camera's cone | rotors |
|---|---|---|---|---|---|
| 45 (flown) | 0.25 g | 42.3 s | 64 deg | 37 % | below idle 0.36 s at the top of the climb to 9t |
| 90 | 0.25 g | 42.3 s | 0 deg | | below idle 0.51 s, the same place |
| **90** | **0.7 g** | **44.2 s** | **0.3 deg** (95th percentile 175 deg: the turn after a crossing to a gate behind) | **86 %** | 284-1176 rad/s: within the range |

At the top of the climb to 9t the thrust falls to 0.65 g, and the roll, the pitch and the
handoff's turn of the nose together need more difference between the rotors than four at 2 N
each have; a floor of 0.7 g on the thrust costs 1.9 s and gives them it.

Flown with 90 deg/s and 0.7 g: all 23 crossings in order (1-10 twice, then lap 3's gate 1), the
tracking error median 1.3 cm and largest 4.8 cm, no strike (least clearance 0.44 m); a rotor
touched its idle on 116 of 47,178 ticks (the reference stays within the range; the feedback and
the motors' lag take the last of the margin at 9t's top). In Gazebo: 47.2 s played in 48.7 s;
the overlay names the gate the nose is on, and the overview rings it in yellow.

The fake camera's cone is an azimuth only, as the stack's fake: it does not know the picture's
height, so a banked drone "sees" a gate that is below its picture (the 86 % is an upper bound),
and it has no occlusion and no near-field rule. `--vision camera` takes the fixes from the
camera's picture instead ([Faster, and the camera's tilt](#faster-and-the-cameras-tilt)).

## Faster, and the camera's tilt

Added 2026-10-13. Two questions: how much faster the model flies the course with a larger tilt
and looser timing limits, and whether a camera can still see the gates at those attitudes. The
stack's course law flies a 10 deg tilt (`--course-tilt-max-deg`, at most 20) and Gollum's camera
is mounted nearly level (`camera_tilt_deg` -2.2): 74 deg across, but only 22 deg above its axis
and 24 below. Pitched 40 deg forward, that camera's top edge is 20 deg below the horizon, and a
gate ahead at the drone's height is out of the picture.

### The camera (`camera.py`)

The stack's camera (`camera_model.py`): the optical axis is body x turned up by the mount's tilt,
the lens at `camera_offset_body_m`, the picture the calibration's (`--camera gollum`, the
default; `sim` is Gazebo's 90 deg pinhole), through a pinhole without the lens's distortion
(Gollum's moves the corners by under 1 %). `--cam-tilt` replaces the file's tilt. A gate is
**seen** when its opening's centre is in the picture (a bearing), **whole** when the frame's four
outer corners are (corners, a range).

The measure is each crossing's **approach**: the camera's frames (30 a second, on the flown
attitude) while it is the next crossing, as the handoff law counts them, and 3-15 m away. Inside
3 m the 2.7 m frame no longer fits in the picture's 46 deg of height, and the map fusion refuses a
bearing within 2 m. Gate 9b has no approach: the path loops down to it from 9t, 2.7 m above, so
it is never 3 m away while it is next, whatever the camera. `fit`'s summary gives the shares,
the worst crossing and the share of frames with any gate whole in the picture; `fit.png` gains a
row: the next gate's height in the picture over time, and each crossing's shares.

### Time and the camera against the tilt limit (`fly.py sweep`)

The handoff law at 90 deg/s with the 0.7 g floor (its fixes from the cone), each flown, judged on
the flown attitude. "Faster timing" is `--smooth-s 0.2 --rate-max 800`: the speed's smoothing
window at speed from 0.3 to 0.2 s, and the path-rate cap (the body rate the path's curvature rate
asks for, `v^3 |p'''|`) from 400 to 800 deg/s.

| tilt limit | time, today's timing | time, faster timing | flown (faster): largest error, rotor ticks at a limit | the gate seen on its approach (faster), camera -2.2 / 10 / 15 / **20** / 25 / 30 / 40 deg up | whole, the same |
|---|---|---|---|---|---|
| 30 | 56.3 s | 54.3 s | 2.6 cm, 66 | 52 / 97 / 98 / **96** / 90 / 84 / 59 % | 10 / 29 / 40 / **60** / 58 / 46 / 10 % |
| **40** | 48.6 s | **46.1 s** | 5.0 cm, 72 | 42 / 73 / 88 / **95** / 89 / 83 / 65 % | 8 / 24 / 27 / **34** / 40 / 47 / 30 % |
| 45 | 46.6 s | 43.2 s | 5.8 cm, 35 | 40 / 65 / 77 / **86** / 87 / 83 / 66 % | 11 / 20 / 21 / **27** / 30 / 36 / 34 % |
| 50 | 45.2 s | 40.9 s | 6.2 cm, 264 | 38 / 57 / 67 / **77** / 81 / 83 / 67 % | 11 / 20 / 21 / **25** / 26 / 28 / 34 % |
| 55 | 44.2 s | 39.1 s | 7.4 cm, 364 | 39 / 55 / 62 / **69** / 74 / 77 / 66 % | 10 / 20 / 20 / **23** / 23 / 23 / 27 % |
| 60 | 43.6 s | 37.8 s | 8.2 cm, 495 | 38 / 49 / 56 / **61** / 66 / 68 / 62 % | 10 / 18 / 17 / **20** / 20 / 21 / 27 % |

Every row's reference is within the rotors' range and every flight clears every frame by at least
0.42 m. What it says:

- **The time.** Up to 55 deg the tilt is what binds; past it the path-rate cap does (on the path's
  own heading, 31 % of the path at 55 deg, 57 % at 65), which is why today's timing gains only
  0.6 s from 55 to 60 deg. The smoothing costs 5-9 s against the bang-bang profile everywhere.
  With both loosened the course is 2.5 s faster at 40 deg and 5.1 s at 55; past 55 deg each 5 deg
  gains about a second while the rotors' margin goes (65 deg: 36.8 s, 669 ticks at a limit,
  9.5 cm).
- **The floor stays.** `--thrust-min` 0.25 or 0.5 instead of 0.7 takes the rotors out of their
  range at the top of the climb to 9t at 40 and 55 deg, as it did at 55 deg before.
- **The camera.** Today's mount sees the next gate on 40-50 % of its approach at any tilt limit:
  on the approaches the drone is pitched 10-30 deg down and the gates are above its picture.
  Tilted up 20 deg it sees it on 95 % at 40 deg and 86 % at 45; more tilt loses the slow parts
  (the start from the hover, the climb to 9t, and at 55 deg the braking before gate 8), where the
  drone flies level or nose up and the gate falls out of the bottom. 40 deg up is a camera for a
  drone that holds 35-40 deg of pitch, which this course's turns do not let it. The whole frame
  is rarer (a 2.7 m frame needs the gate within about 8 deg of the picture's centre at 5 m): its
  best is 25-30 deg up.

### The handoff law on the camera's picture (`--vision camera`)

At 40 deg, faster timing, the fixes from Gollum's camera (`fit --tilt-max 40 --smooth-s 0.2
--rate-max 800 --yaw handoff --yaw-dps 90 --thrust-min 0.7 --vision camera`):

| `--cam-tilt` | fixes | the nose's gate in the picture | the approach: seen / whole | any gate whole, 3-15 m | the gates the nose went to |
|---|---|---|---|---|---|
| -2.2 (today's mount) | 1560 | 44 % | 42 / 8 % | 15 % | 27: gate 6 handed to 7, back to 6 and to 7 again on both laps |
| **20** | **2857** | **81 %** | **95 / 34 %** | **47 %** | 21: each gate once, but 9b |
| 25, at 55 deg | 1833 | 65 % | 74 / 23 % | 36 % | 25: 6 and 7 again |

Both 40 deg flights fly the same path on the same clock (46.1 s, no rotor at a limit, 5.0 cm at
most): the camera changes only what the law sees, and so where the nose points. On today's mount gate 6 leaves the picture on its
approach, is handed off after 0.5 s within 1 m of its plane, comes back into the picture and
releases the handoff: the nose swings to 7 and back. Tilted up 20 deg it does not. 9b is handed
off as 9t is crossed: it was seen under 9t, has been out of the picture for 0.5 s, and its plane
is 9t's, so the nose goes on to 10 while the path loops down through 9b (which it never sees
from more than 2.7 m, where the map fusion's near-field rule would refuse it anyway).

In Gazebo (`fly.py gazebo`) the drone camera is the flight's: Gollum's intrinsics at the
bundle's 640 x 360, tilted up as the flight's, so the FPV picture is the one these numbers count
(`--cam-tilt` shows another tilt on the same flight). The 40 deg, 20 deg-up flight: 49.1 s played
in 50.6 s, each camera at 21 pictures a second.

### The target: 50 deg

Chosen 2026-10-13 (owner): 50 deg of forward tilt. The model's defaults have been the target's
since: `--tilt-max 50` with the faster timing (`--smooth-s 0.2 --rate-max 800`). Why not more:
past 55 deg the path-rate cap and the rotors bind and each 5 deg buys about a second (the table
above). And the prop's thrust falls with the air through it (UIUC's wind tunnel, the APC 8x4
standing in for Gollum's Master Airscrew 3M 8x4.1: half the static thrust at an advance ratio of
0.40, none at 0.68; at the ceiling's 255 rev/s, 21 and 35 m/s along the shaft). Flat out, the
model holds 55 deg level to 27 m/s, 65 deg to 18.5 m/s and 75 deg only to 5 m/s, where holding it
takes 93 % of the four rotors' static thrust. The course at 75 deg is 33-36 s on paper and the
model cannot fly it. That loss is not in the model; at 50 deg the air along the shaft reaches
7 m/s, and with the loss the fastest rotor goes from 1270 to 1284 rad/s of 1600, the time the same.

At 50 deg, the handoff law at 90 deg/s with the 0.7 g floor, its fixes from Gollum's camera tilted
up 25 deg (`fit --yaw handoff --yaw-dps 90 --thrust-min 0.7 --vision camera --cam-tilt 25`):

| | |
|---|---|
| time on the path | **40.9 s** (bang-bang 35.8 s); 46.1 s at 40 deg, 39.1 s at 55 |
| speed | mean 6.7 m/s, top 12.1 m/s |
| the tilt, flown | forward (nose down) at most 48.5 deg, braking 39.8, sideways 50.5; the two together 50.6 deg, over 50 for 0.24 s of the 44 s |
| rotors | the reference 388-1246 rad/s (78 % of the ceiling); flown, no rotor at a limit in 43,938 ticks |
| flown | tracking error median 1.1 cm, largest 5.7 cm; no strike, the least clearance 0.44 m |
| the camera | the next gate seen on 78 % of its approach (the worst, 56 %, the climb to 9t), whole on 27 %; the nose's gate in the picture 69 % of the time; 2204 fixes; 6 handed to 7 and released, 9b passed over |

With the timing as it was before the two fixes in [the timing's](#the-spline-timed-for-the-model-timingpy)
steps 4 and 5 (the same 40.9 s), the flown tilt reached 54.2 deg in the turns and 50.1 forward.
Tilted up 30 deg the camera saw 83 %, but 39 % on the climb to 9t; 20 deg up, 77 %; today's
mount, 38 %.

Flying it on the real track takes the stack, set today for 10 deg and 1.5 m/s, changed. None of
this is changed here:

- `--course-tilt-max-deg` 10, refused above 20 (`args.COURSE_GAIN_BOUNDS`);
- `--course-cruise` 1.5 m/s, and the speed cap that follows it (`--v-cap-factor` 3: the course
  lands above 4.5 m/s); `--course-a-lat-max` 0.8 m/s^2, where a 50 deg bank gives 11.7;
- `--max-tilt-deg` 60 (a kill) and Betaflight's ANGLE `level_limit` 55 (`--level-limit-deg`):
  the model's flown tilt peaks at 50.6 deg, 9 and 4 deg under them;
- the camera tilted up 25 deg, the pad check (`--pad-pitch-max-deg` 10, an absolute value) made
  relative to the mount, and a start that does not need the whole of gate 1 from the pad: 25 deg
  up sees only its centre and top corners there (whole up to about 23 deg; "Not verified" below);
- the course law is a geometric tracker at a cruise, not a timed trajectory: whether it can fly
  one like this is the open question below.

## A faster line (`line.py`)

Added 2026-10-13. At the 50 deg target the time goes to the path's shape, not the drone's limits:
of each lap's 20.5 s, the climb to 9t, the half-loop to 9b and the run to 10 take 6.1 s (at
2.5 m/s at their slowest), and the loop before gate 6 3.3 s (5.3 m/s). `line.py` moves the knots
of `pq1_knots.json` where the stack lets them move, times each line with `timing.py`, and keeps
the fastest:

- **What moves.** The gate knots stay on their openings' centres (`CourseProgress` checks the
  knots against the map, on the board too); their tangents turn up to 25 deg off the gate's axis
  and climb up to 12 deg (`pq1_spline`'s own clamp). The loop's seven knots (`via_g4_*`) move up to
  2.5 m and turn up to 40 deg; the half-loop's knot (`via_g8_0`) moves south to the arena's edge
  and up or down 0.8 m, its tangent vertical. Both laps fly one line. 45 parameters.
- **What may not happen**, each 100 s a metre on the time: the prop circle within 0.30 m of any
  frame; the path outside the arena (the map's track boundary, 85 x 165 ft, the stricter of the
  PDF's and the survey-shifted one, 1 m in: N -20.3..27.2, E -1.0..22.2); lower than 0.8 m or
  higher than 4.4 m.
- **The search.** CMA-ES (Hansen's tutorial, 2016) from today's knots, 24 lines a generation
  timed in parallel at the 10 cm grid (one generation a second on 24 cores): 500 generations to
  34.88 s, 600 more from there to 34.83 s, converged.

The line is `tools/quad/line50.json`, a knots file in the stack's format (`fly.py --knots`; the
stack's `--course-knots` takes a file too). At 50 deg, the handoff law at 90 deg/s with the 0.7 g
floor, its fixes from the camera 25 deg up:

| | today's knots | the line |
|---|---|---|
| time, the timing's defaults (smoothing 0.2 s) | 40.94 s | 34.83 s |
| time, smoothing 0.15 s | 40.00 s, a rotor at a limit on 85 ticks | **33.93 s**, none |
| path | 273.6 m | 259.1 m |
| speed | mean 6.7 m/s, top 12.1 | mean 7.6 m/s, top 15.6 |
| flown (smoothing 0.15 s) | tilt to 51.0 deg | tilt to 50.1 deg (forward 49.3), tracking error 5.0 cm at most |
| least clearance | 0.44 m | 0.34 m, gate 9t |
| the camera | the gate seen on 78 % of its approach (smoothing 0.2 s) | 74 % (the climb to 9t: 12 %); whole 22 % |
| the nose | 6 handed to 7 and released, 9b passed over | 6 handed to 7 and released, and 9b handed to 10 and back, on both laps |

What the search did: it turned the tangents at gates 2, 4, 9t and 10 by about 20 deg so each gate
is taken on the way to the next, pulled the loop before gate 6 tighter (2.5 s a lap instead of
3.3: shorter, if slower at its tightest), and left the half-loop under
9t where it was. That one is set by the floor: over 9t's crest the thrust may fall no lower than
0.7 g, so the path may curve down at no more than 0.3 g. The floor costs 1.0 s on this line, all
of it there, and is needed there: at 0.6 g a rotor goes under its idle at 9t's crest, at 0.65 g
the reference keeps them in range but in flight a rotor sits at a limit on 150 ticks.

Settings on the line, each flown (the handoff law, the camera 25 deg up):

| floor | smoothing | path-rate cap | time | a rotor at a limit (ticks) | tilt flown |
|---|---|---|---|---|---|
| 0.7 g | 0.2 s | 800 deg/s | 34.83 s | 0 | 50.1 deg |
| **0.7 g** | **0.15 s** | **800 deg/s** | **33.93 s** | **0** | **50.1 deg** |
| 0.7 g | 0.1 s | 800 deg/s | 33.33 s | 46 | 51.0 deg |
| 0.65 g | 0.1 s | 1200 deg/s | 32.67 s | 205 | 51.7 deg |

The line was searched with the smoothing at 0.2 s; flown at 0.15 s it is 0.9 s faster and as
clean, and on today's knots 0.15 s is not (85 ticks), so the timing's default stays 0.2 s. In
Gazebo (`fly.py gazebo`): `videos/quad8_line50_33s.mp4`.

### Steeper cameras: 35 and 45 deg up

Added 2026-10-13. A camera tilted further up looks level at a steeper pitch, so it pairs with a
larger tilt. Gollum's camera has a gate at its own height in its picture from (its tilt - 24) to
(its tilt + 22) deg of pitch; in steady flight 35 deg up looks dead ahead at 18.7 m/s and 45 deg up
at 23.7 m/s (the model's drag; 10.0 and 12.3 m/s with the V5 drag fitted on our flights at
1.5 m/s), and below 7.3 and 12.3 m/s (4.6 and 7.0) it does not see a gate at its height at all.
Each line was searched from `line50.json` at its tilt (`line.py --cam-tilt`, smoothing 0.15 s,
600 generations), the search not letting the camera see the next gate on less of the approaches
than the start's line did, less 2 points (`sight()`: the thrust along the profile's, the nose on
the gate; it reads 2-6 points above the flown share). Flown with the handoff law on the camera:

| | 50 deg, camera 25 up (`line50.json`) | **55 deg, camera 35 up** (`line55c35.json`) | 60 deg, camera 45 up (`line60c45.json`) |
|---|---|---|---|
| time | 33.93 s | **32.06 s** | 30.39 s |
| speed | mean 7.6 m/s, top 15.6 | mean 8.1 m/s, top 17.5 | mean 8.6 m/s, top 19.2 |
| tilt flown | 50.1 deg (forward 49.3) | 56.4 deg (forward 54.9, sideways 56.1) | 67.1 deg (forward 59.7, sideways 67.0) |
| a rotor at a limit | none | 144 ticks (0.4 %) | 207 ticks (0.6 %) |
| tracking error, largest | 5.0 cm | 5.8 cm | 11.0 cm |
| least clearance | 0.34 m | 0.34 m | 0.35 m |
| the next gate on its approach: seen / whole | 74 / 22 % | 75 / 29 % | 70 / 28 % |
| the nose's releases | 6/7, 9b/10 | 3/4 (lap 1), 6/7, 9b/10 | 9t/9b, 6/7 (lap 2), 9b/10 |

35 deg up at 55 deg is 1.9 s faster than the target at the same view, its rotors at a limit for
0.4 % of the flight and its flown tilt 1.4 deg over Betaflight's 55 deg angle limit. 45 deg up at
60 deg is 1.7 s faster again, at the model's edge: the rotors saturate in the fast turns, the
attitude overshoots its 60 deg by 7 (the stack's 60 deg tilt kill would end the flight there), and
the tracking error doubles. Neither camera sees gate 1's centre from the pad (past about 34 deg up;
["Not verified"](#running-it) below), where the stack's start pose and pad pitch come from.
In Gazebo: `videos/quad8_line55c35.mp4`, `videos/quad8_line60c45.mp4`.

!!! warning "A line for the model"
    It was searched against this model's limits, not the stack's or Gollum's. The gates are
    passed up to 22 deg off their axes, so the camera sees them obliquely and the detector's
    corners from the side; the prop circle passes 0.1 m nearer the frames (0.34 m of clearance
    at 9t, 0.44 m on today's knots); and the stack has never flown it (`--course-knots` would,
    at 1.5 m/s).

## The controller (`control.py`)

Lee, Leok and McClamroch 2010's geometric tracking on SE(3), with the flatness feed-forward
(body rates and their rates) of the timed reference, the drag compensated with the model's own,
the rotors' thrusts through the mixer clipped to their range. Gains as natural frequencies:
position 2.5 rad/s, attitude 16 rad/s (yaw 6), damping 0.9. It is not the stack's course law
nor Betaflight: it is the literature's loop for a flat trajectory, so what the model does is the
trajectory's doing.

## What it gave (2026-10-08, WSL2, the whole course)

`python3 -s tools/quad/fly.py fit` on the default path (both laps, 273.6 m, to the course's stop),
with that day's defaults (`--tilt-max 55 --smooth-s 0.3 --rate-max 400` gives them again; the
defaults since 2026-10-13 are [the 50 deg target's](#the-target-50-deg)):

| | |
|---|---|
| time on the path | **42.3 s** (the bang-bang profile 34.7 s), from rest to rest |
| speed | mean 6.5 m/s, top 12.0 m/s (the leg after gate 5, on both laps) |
| what binds | the tilt: the thrust peaks at 19.7 m/s^2 of the 30.6 allowed |
| the reference | tilt to 57.6 deg (the 55 deg limit plus the low-pass's overshoot); body rate 95th percentile 212 deg/s, top 333 deg/s; off the spline 0.5 cm at most |
| rotors | 490-1119 rad/s, 70 % of the ceiling at most: within the range everywhere |
| flown | tracking error median 1.4 cm, 95th percentile 3.4 cm, largest 5.2 cm; no rotor saturated in 45,317 ticks; at rest 0.0 cm from the end after the hold |
| gates | no strike; the prop circle (0.277 m) cleared every frame by at least 0.44 m (0.47 m is the opening's centre) |
| compute | the timing 2.7 s, the flight 14 s |

`fit.png` beside `flight.npz` has the speed profile (with the maximum-velocity curve and the
bang-bang profile), the plan coloured by speed, the rotor speeds against their range, the tilt
and body rate, the tracking error and the height along the path.

In Gazebo (`fly.py gazebo`, headless on the RTX 5070 Ti): 45.3 s of flight played in 46.8 s, the
poses at about 60 a second, each of the three cameras at 19-20 pictures a second, `gazebo.mp4`
(1920 x 720, H.264, 30 frames a second of wall clock).

## Running it

WSL2, with what the Gazebo profile already needs (numpy, scipy, matplotlib, OpenCV, PyYAML, Gazebo
Harmonic and its Python bindings):

```bash
python3 -s tools/quad/fly.py fit --out ~/quad8                       # the whole course, at the 50 deg target
python3 -s tools/quad/fly.py fit --yaw handoff --yaw-dps 90 --thrust-min 0.7 --vision camera --cam-tilt 25 \
    --out ~/quad8_t50c25                                             # the target with the stack's yaw law and camera
python3 -s tools/quad/fly.py fit --knots tools/quad/line50.json --smooth-s 0.15 --yaw handoff --yaw-dps 90 \
    --thrust-min 0.7 --vision camera --cam-tilt 25 --out ~/quad8_line50   # the faster line: 33.9 s
python3 -s tools/quad/line.py --out ~/line50                         # search a line (~7 min for 500 generations)
python3 -s tools/quad/line.py --x0 ~/line50/x.npy --sigma 0.08 --out ~/line50b   # and on from where it stopped
python3 -s tools/quad/line.py --x0 ~/line50b/x.npy --tilt-max 55 --cam-tilt 35 --smooth-s 0.15 \
    --generations 600 --sigma 0.15 --out ~/line55c35                 # a line for a camera 35 deg up at 55 deg
python3 -s tools/quad/fly.py fit --knots tools/quad/line55c35.json --tilt-max 55 --smooth-s 0.15 --yaw handoff \
    --yaw-dps 90 --thrust-min 0.7 --vision camera --cam-tilt 35 --out ~/quad8_line55c35   # 32.1 s
python3 -s tools/quad/fly.py fit --out ~/quad8s --stop-after-gate gate_2
python3 -s tools/quad/fly.py fit --params my_drone.yaml --tilt-max 45 --thrust-frac 0.6
python3 -s tools/quad/fly.py fit --yaw handoff --yaw-dps 90 --thrust-min 0.7 --out ~/quad8h   # the stack's yaw law
python3 -s tools/quad/fly.py fit --tilt-max 40 --smooth-s 0.2 --rate-max 800 --yaw handoff --yaw-dps 90 \
    --thrust-min 0.7 --vision camera --cam-tilt 20 --out ~/quad8_t40c20       # 40 deg, the camera 20 deg up
python3 -s tools/quad/fly.py sweep --yaw handoff --yaw-dps 90 --thrust-min 0.7 --fly --out ~/quad8_sweep   # ~20 s
python3 -s tools/quad/fly.py sweep --tilt 40 --cam-tilt file,15,20,25 --smooth-s 0.2 --rate-max 800 --fly
python3 -s tools/quad/fly.py gazebo ~/quad8/flight.npz                # headless, recorded
python3 -s tools/quad/fly.py gazebo ~/quad8/flight.npz --gui          # Gazebo's window too (WSLg)
python3 -s tools/quad/fly.py gazebo ~/quad8_t40c20/flight.npz --cam-tilt 0   # the same flight, another camera tilt
python3 -m pytest -q -p no:cacheprovider tools/quad/test_quad.py
```

`fit` exits 1 when the timed path leaves the rotors' range or the flight strikes a gate.

### The Gazebo world

The stack's own (`tools/ros2/gazebo_world.py` from a bundle of the Gazebo profile, made once and
kept as `bundle.json` beside the output), with the show's models added: the airframe drawn to the
model's size, the timed spline as dots coloured by speed, a chase camera 1.8 m back along the
flown path, a camera straight above the course (the drone and its trail drawn onto its picture).
The drone's own camera masks the show's visuals out, so its picture is the world as the
detector would see it; the show's cameras mask out the stack's drone plate. Gazebo only renders,
as in the stack's simulator: each pose is set where `flight.npz` says, in real time.

One thing about Gazebo's Python bindings, found here: once a process subscribes to camera
pictures, a blocking service request from the same process waits out its whole timeout (the
reply waits behind the pictures' callbacks for Python's lock, which the waiting request holds),
although the server applies the request at once. `set_pose` measured 1 ms without the
subscriptions and the full timeout with them. `gz_show.py` probes the server before
subscribing and then sends each pose with a 5 ms timeout, not waiting for the reply.
`gz_pose.py`, which subscribes to nothing from Gazebo, is not affected.

!!! warning "Not verified"
    - **It is not Gollum.** Mass, inertia, arm, the rotors' range, the motor lag and the
      parasitic drag are estimates for a generic 8-inch quad; only the prop's coefficients are
      measured, and on a different prop (an APC 8x4, in a wind tunnel at up to 7000 RPM; the
      hover is at 7500). Gollum flies Master Airscrew 3M 8x4.1 props, which the UIUC database
      does not have (its nearest from that maker is the glass-filled 8x4, `magf_8x4`). Fitting Gollum's logs replaces `quad8.yaml`'s numbers: the attitude's
      response for the inertia, a full-throttle climb for the rotors' ceiling, the V5 drag fit.
    - **Its limits are a choice.** The time is set by the 50 deg tilt; `--tilt-max`,
      `--thrust-frac`, `--v-max` and the timing's other `Limits` move it.
    - **The camera is a pinhole, not a detector.** "Seen" is the opening's centre in the
      picture, "whole" its four corners: no distortion, no motion blur at 10 m/s, no occlusion
      by a nearer gate, no detection range. That a gate is in the picture is necessary for a
      fix, not sufficient.
    - **An uptilted mount needs the stack changed.** The pad check refuses a takeoff when the
      measured camera pitch is beyond `--pad-pitch-max-deg` (10 deg, an absolute value: "the
      mount has flopped"), so a mount tilted 20 deg up would be refused until that check is made
      relative to the mount's tilt. And the start pose and the pad's pitch come from gate 1 seen
      from the pad (the lens 8.5 cm up, gate 1 7.3 m ahead: its frame from -0.3 to 20 deg above
      the lens, its centre at 10.2, the picture reaching 24.1 deg below its axis). Up to about
      23 deg up the camera has the whole of gate 1; 25 deg up (the 50 deg target's) its centre and
      top corners only; past about 34 deg not its centre, past about 44 deg none of it. Hovering
      level at gate 1's height, 20 deg up has the centre and 25 deg up does not. So past about
      23 deg the stack's start needs another way to its pose and its pitch.
    - **It does not fly the stack.** The course law, the estimator and the detector are not in
      this loop: the controller knows the true state. Whether the stack's own law could fly a
      timed reference like this one is another question. For `line50.json` it was asked on
      2026-10-14 (`diagnostics/2026-10-14_sim_racing_line_rungs/README.md`, simulator only): on the
      true state, with the line's own speed table and the thrust map made square, the stack's law
      flew both laps in 34.93 s once in eight (the margins at gates 1, 3 and 10 are a few
      centimetres), and at 0.8 of the line's speed every time (42.9 s); on a perfect-corner camera
      the estimate is short of ranged fixes at racing tilt (the detector's body-frame normal-tilt
      rule) and the closed loop strikes gate 5.
    - **The FPV picture's bottom edge** shows the stack's drone plate when the drone banks
      (`gazebo_world.py` puts a 0.25 m plate 6 cm under the camera). It does in the stack's own
      Gazebo flights too; nothing here changed it.
    - **The FPV picture is the undistorted render.** Since the Gazebo profile flies Gollum's
      calibrated camera (2026-10-09, [ros2.md](ros2.md) "The real camera in the sim"), the drone
      camera renders the 2230 x 1272 pinhole the stack's relay distorts; `gz_show.py` reads it
      straight off Gazebo, so its FPV panel is that pinhole, not the drone's distorted picture.
