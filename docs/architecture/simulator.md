# The simulator: specification

The first-principles simulator of Gollum: a rigid body on four rotors, a DC motor and ESC per rotor,
a battery, the aerodynamics, the FC block, and the sensors as the stack reads them. It replaces
the current plant (`native/sim/quad_plant`), which is not grounded in Gollum (owner, 2026-10-25).
This page is the spec written before the code (the plan's Phase 1): the state, every equation
and its source, the frames, the units, the interfaces, the parameter table with each value's
source and range, and the acceptance metrics with their thresholds, fixed before anything is
fitted.

**Status: spec approved (2026-10-26).** Every drone (Bilbo, Frodo, Gollum) flies the same motors
and props (owner, 2026-10-26).

### Progress

| Phase | State |
|---|---|
| 0, 1 | done 2026-10-25: this page, `tools/sysid/manifest.py` |
| 2, the dynamics core | **done 2026-10-26**: `native/sim/{rigid_body,rotor,motor,battery,aero,contact,plant}`, `test_plant` 12 of 12; its 9 broken variants all caught (`test/mutate_plant.sh`); RotorPy's tumbling 3 s flown to 0.12 mm, 0.0014 deg, 1.1e-4 rad/s (`tools/sysid/rotorpy_fixture.py`). At §6's nominal values it hovers at duty 0.313, 7674 rpm, 23.74 V, 10.4 A; the motor's spool-up time constant 19.4 ms, as its closed form. Not yet wired into `sim_node` (Phase 6) |
| 3, the FC block | **done 2026-10-26**: the real Betaflight in lockstep at 8 kHz / 4 kHz with DShot, its telemetry, the RPM filter, dynamic idle and the dynamic notch; six runs of 24 s bit-identical; 12x real time (`tools/betaflight/lockstep.patch`, `lockstep_fly.cpp`). 0185's sticks replayed through it on the nominal (unfitted) plant: p90 0.32 / 0.33 deg, correlation 0.897 / 0.951, lag +0.03 / 0.00 s: threshold C (0.30) not yet met, before Phase 5's fit |
| 4, the sensors | **done 2026-10-26** for the lockstep path: `native/sim/sensors/imu` (noise, bias walk, vibration at 1x and 3x the rotors' speed going with its square, the chip's 258 Hz anti-alias filter; `test_imu` 6 of 6, 3 broken variants caught), the pack's current through Betaflight's own meter, what the stack reads back recorded as its poller polls (`lockstep_fly --imu-out`). On the pad, datasheet noise alone gives the gyro 0.45-0.48 counts sd as MSP reports it (Gollum's 0175: 0.55); the accelerometer 0.09-0.17 against 0.28-0.45 -- Phase 5 fits both. Not yet: the link's UART timing and the camera's timing in the ROS graph (Phase 6, where the stack runs) |
| 5, the fits | **done 2026-10-26** (§6.2): `tools/sysid/fit_drag`, `fit_hover`, `fit_attitude`, `fit_imu_noise`, `fit_vibration` (C++); the results in `tools/ros2/plant/gollum_plant.yaml`. Gollum's logs hold more than one airframe (pool-noodle landing gear on 09-19's 0105-0135 only, longer legs without them for some tests, the owner): the finals build (0154 onward) is fitted on its own runs and scored on 0185 |
| 6, validation | **wired and scored 2026-10-26** (§7.4): `sim_node plant_file:=` flies `native/sim/plant.hpp` under the real Betaflight in the ROS graph, DShot and its telemetry in both SITL builds (`tools/betaflight/dshot.patch`); the stack in Gazebo on `gollum_plant.yaml` armed, took off, hovered and flew the course to its stop after gate_1 (s 20.3 m, no strike); rerun 2026-10-26 on the refit file, 5 of 5 clean (at the vibration 4, 4, 8 first committed, 2 of 5 struck a bar, §6.2). On 0185 (held out): A, B, C, D, H pass; I passes on attitude and acceleration and misses on vertical speed (0.192 m/s: the held-out 1.4 % of C_T0, §7.4); postdiction 1 (the 100 Hz walk) partly; E, F, G, J are not scored yet (§7.4). Redone 2026-10-26 by airframe (§6.2): drag and the pack fitted on the finals build, replays from each run's own pack voltage |

## 0. Inventory: what exists, and what is kept

Read 2026-10-25 from `main` (4b9b273) and `origin/neel_checkpoint_10_23`. "Keep" is reused with its
own test here; "rewrite" is replaced by the model below, its tests and numbers mined; "drop" is
not carried.

### The plant on `main` (`native/sim/quad_plant.{hpp,cpp}`, with Betaflight simulator additions)

| Component | What it is | Grounding | Verdict | Why |
|---|---|---|---|---|
| Thrust map | `(m g/4)·(o·(V/v_ref)^v_exp / o_hover)^exp` on the stack's hover throttle 0.215 and exponent 2 | the flight law's own model fed back into the plant | **drop** | the plant must not share the controller's assumption; replaced by C_T ω² (§3.2) |
| Thrust ceiling | a cap at thrust-to-weight 4 | estimate | **drop** | comes out of the motor and battery (§3.3, §3.5) |
| Motor lag | first-order lag on thrust, τ 0.05 s | the V5 model's `MODEL_TAU_A`, airframe unrecorded | **drop** | the DC motor and rotor inertia (§3.3) |
| Yaw torque | 0.016 N·m per N | a PX4/RotorS value | **rewrite** | from C_P/C_T (§3.2) |
| Rotational damping | 0.002 N·m·s/rad | unconstrained | **drop** | no basis |
| Drag | quadratic 0.0493 /m horizontal, linear 0.495 /s vertical | V5 `MODEL_KQ`/`MODEL_DZ`, airframe unrecorded | **drop** | rotor drag and body drag (§3.4) |
| Battery | one resistance 0.0816 Ω, current from (T/W)^1.5, capacity 20 Ah (the dump's vendor default) | run 0090 lumped; the packs are 5 Ah | **rewrite** | two branches, current from the motors (§3.5) |
| Pad contact | z = 0 clamp, level and still | gtest | **keep** | simple and correct |
| Gate strike | a sphere r 0.27 m against the four members of each gate | gtest; frame sizes from the map | **keep** | the radius from the measured arm and prop circle |
| Hand-written ANGLE FC | angle loop, rate PID with Betaflight's scalings | gains from the dump; 0185 stick replay p90 0.60/0.64° against the Betaflight simulator's 0.28/0.27° | **rewrite** | no throttle curve, thrust_linear, TPA, dynamic idle, filters, RC smoothing, anti-gravity, d_max, feedforward; **AIRMODE off where Gollum's dump has it on** (§4) |
| Mixer | QUADX, scaled when the spread exceeds 1 | the legacy mixer rule, not 4.4.3's | **rewrite** | 4.4.3's mixer with AIRMODE (§4) |
| `throttle_curve` | integer port of `rc.c`'s throttle LUT | gtest | **keep** | faithful; one copy with `ctl::bf` |
| `thrust_of_output` | a motor output turned back into a stick throttle | gtest | **drop** | the motor output drives the ESC duty directly (§3.3) |
| `step_motors` | the plant integrated on an FC's motor outputs | gtest; flew the whole stack | **keep** (interface) | the Betaflight simulator's seam (§2) |
| `bf_sitl.{hpp,cpp}` | UDP state and motors, CRSF radio to the Betaflight simulator | flown; 20 of 20 starts arm | **keep** | the FC block's reference (§4) |

### The sensors in `sim_node.cpp`

| Component | What it does now | Verdict | Why |
|---|---|---|---|
| IMU | truth in counts, white noise 5 / 8 counts armed, a constant +0.12 m/s² on z, sent 1 ms late, no jitter | **rewrite** | §5.1-5.3; Neel: the gyro 1.4-3x and accel z 1.9x noisier than 0185 |
| FC attitude | truth + white 0.2°, truncated to 0.1° | **rewrite** | Betaflight's estimator (§4.3); 75-160x the real PSD above 1 Hz, no level drift |
| Altitude | true height and vertical speed | **rewrite** | the baro as the FC reports it (§5.5) |
| Battery | the plant's V/A/mAh truncated | **rewrite** | the FC's filters (§5.5) |
| Fake vision (`vision:=map`) | sightings from the true pose | **keep** | the regression cases' fake |
| Toy plant | attitude lag on the stick | **keep** | the 14 regression cases only |

### Legacy Realism Branch (`checkpoint_10_23`)

| Component | Verdict | Why |
|---|---|---|
| Legacy realism plant (`quad_plant` +373 lines; the `Realism` struct, every switch default off) | **rewrite** | the body physics is still Alex's; mined for the Betaflight terms, test cases and literature |
| `Realism.rotor_drag` (linear drag ∝ ω, at the rotor plane) | **rewrite** | becomes §3.4's rotor drag |
| `Realism.inflow` | **rewrite** | its solidity 0.125 assumes **2 blades** (Gollum's are 3), its gain 0.4 is fitted; §3.2 is momentum theory on the prop's own C_T |
| `Realism.ground_effect` (Cheeseman-Bennett) | **keep** (port) | literature, §3.4 |
| `Realism.spool` | **drop** | the DC motor covers it |
| `Realism.rotor_inertia` (4.5e-5 kg·m², a 2-blade estimate) | **rewrite** | §3.3 with the 3-blade prop |
| `Realism.rc_smoothing`, `iterm_relax`, `throttle_boost` | **keep** in §4 | values from the dump, checked against the simulator |
| `Realism.fc_filters` | **keep, fix** | its D-term 30-60/60 Hz is PID profile 0's; profile 2, the flown one, is 37-75/75 |
| `disturbance.{hpp,cpp}` (OU force and level drift, IMU delay) | **keep the mechanism, rewrite the numbers** | its 44 ms stick delay and -0.17 m/s² push stand in for causes §3-§5 model; only the residual is kept (§5.4) |
| `corner_sensor` | **keep** | a vision rung, not plant physics |
| `ctl::bf` / `aigp.control.fc_throttle` (4.4.3's throttle path) | **keep**, verified against the simulator (§4.1) | a faithful port; it also sits in flight code (`--course-law ohio`) |
| His `gollum.yaml` | cross-checks only (§6) | see each value in §6 |
| The visuals (venue, camera stage, world, corners, parity, sensor model) | **keep**, brought in late (plan Phase 6) | `venue/sensor_fit.json` was fit offline from real/rendered 0185 frames |

Archived flight logs (not in repo): Frodo 0192, 0199, 0200 (two of the three "quiet-accelerometer" runs
his level-drift and force fits rest on), Frodo's dump `2026-09-22_2_mask15_dump`, and the renders.

### What reproduces (Phase 0, 2026-10-25, WSL Ubuntu 22.04)

| Result | Reproduced |
|---|---|
| `tools/replay/run.py check` and `--native-all` | 15 of 15 SAME each (4b9b273) |
| the full course in Gazebo, without the near-field rule | **struck gate 9t's left post at 1.46 m/s** at s 107 m, as expected (his fuse-everything flight struck the same post at 0.88 m/s) |
| The 0185 stick replay into the Betaflight simulator | p90 0.28° roll, 0.27° pitch (0.29 / 0.27 before); the hand-written FC 0.60 / 0.64°; RMS 1.51 / 0.95° against 1.55 / 0.99° |
| Neel's venue-look flight | not attempted: Phase 6, with his data |

## 1. Purpose, and what it must get right

The simulator is where vision, control and FC work is validated before the finals (no drone until
then). It must therefore reproduce what the drone **did**, at the stack's own interfaces (MSP in,
MSP out, the camera), before it is trusted to say what the drone **will** do. The measured
sim-to-real gap it closes first (Neel, 0185 and eight runs): 2-3x the vertical and lateral
disturbance, ~44 ms more attitude-loop dead time, and the FC's level drift. Speed matters next:
PQ1 flew 1.5 m/s; the finals' faster lines go past what the logs saw (≤ 3.2 m/s in any run), so
whatever cannot be identified there is a range in Monte Carlo, not a number.

## 2. Frames, units, interfaces

**Frames.** World NED, body FRD, as the estimator. The FC's board frame is x forward, y left,
z up; the IMU maps `x,-y,-z` into FRD. Betaflight's SITL takes the accelerometer as (-x,-y,-z) and
the gyro as (x,-y,-z) of its FDM packet (`bf_sitl.cpp`; the accelerometer x is negated). Rotor
order is the plant's: 0 front-right, 1 rear-right, 2 rear-left, 3 front-left (Betaflight's QUADX
motors are 1 RR, 2 FR, 3 RL, 4 FL; its SITL sends them in the ArduCopter plugin's order, which
`BetaflightSitl::motors` maps). Spin, seen from above: front-right and rear-left CCW, rear-right
and front-left CW (Betaflight's QUADX with `yaw_motors_reversed` OFF).

**Units.** SI inside the model. At the seams: MSP counts (512 per g, 16.4 per deg/s, attitude in
0.1°, pitch nose-down positive), DShot commands 48-2047, Betaflight's motor output 0-1.

**Interfaces** (C++, `native/sim/`, as built):

```cpp
namespace aigp::sim {
class Plant {                                     // §3, plant.hpp: rigid body, rotors, motors, aero, pack, contact
    void reset(const Vec3& p_ned, double yaw, bool motors_at_hover = false);
    void set_state(const BodyState& s, const std::array<double, 4>& omega);   // from a logged state
    void step(double dt, const std::array<double, 4>& motor_out, bool armed);  // Betaflight's 0..1, FR RR RL FL
    const BodyState& body() const;  Vec3 specific_force_body() const;
    const std::array<double, 4>& omega() const;  double voltage() const, current() const;
};
// §4, bf_sitl.hpp: the FC is Betaflight itself, in lockstep: one state packet, one 8 kHz tick
FdmPacket fdm_of(const Plant& q, double t);
bool BetaflightSitl::exchange(const FdmPacket& p, std::array<double, 8> serial_bytes,
                              std::array<double, 4>& motor_out, std::array<double, 8>& sent_by_sitl);
}
```

`motor_out` is the mixer's output after Betaflight's throttle chain, the value DShot sends as
`48 + motor_out·1999`, idle included. ANGLE or RATE is Betaflight's own mode, chosen on the
receiver's switches as on the drone (RATE for the geometric controller, later). The pilot's
receiver is CRSF on the drone's UART, the stack's sticks MSP OVERRIDE on another, as on the drone.

## 3. The plant

### 3.1 Rigid body

Newton-Euler in the body frame, the attitude a unit quaternion:

- ṗ = v, m v̇ = m g e_z + R(q) (Σ F_rotor,i + F_drag) + F_contact
- J ω̇_b = Σ (r_i × F_i) + Σ τ_i − ω_b × (J ω_b + Σ J_r ω_i s_i e_z) − J_r Σ s_i ω̇_i e_z
- q̇ = ½ q ⊗ (0, ω_b)

r_i the rotor hub from the centre of mass, s_i = ±1 its spin, J_r the rotor's (prop + bell) axial
inertia: the gyroscopic and reaction terms. RK4 at 1 kHz (the plant's step; the PID runs at 4 kHz,
§4.4, and holds its output between plant steps), the quaternion renormalised each step. Source:
Mahony, Kumar & Corke 2012 (IEEE RAM), "Multirotor aerial vehicles".

### 3.2 Rotors

Per rotor, at rotor speed ω (rad/s), n = ω/2π (rev/s), diameter D:

- T = C_T(J) ρ n² D⁴, Q = C_P(J) ρ n² D⁵ / 2π, along the rotor axis (body −z), Q against its spin
- J = V_a / (n D), V_a the air's speed into the disc along the axis (climb positive)

C_T(J) and C_P(J) are the prop's curves (§6): static values from the nearest published 3-blade
8-inch data, the shape against J from the Master Airscrew 2-blade 8x4's wind-tunnel curve,
normalised; so climb's thrust loss comes from them. In descent
(J < 0) the curve's first segment is extrapolated (thrust rises as the air comes slower into the
disc). Past half the hover induced velocity v_h = √(T / 2ρA) (~3.7 m/s at Gollum's hover) the
rotor enters the vortex-ring state, where momentum theory has no solution: there J is held and the
plant flags it (`Plant::vortex_ring`). No logged flight descends that fast; a flight that does is
outside what the model claims. The edgewise
(translational) inflow is not a separate term: rotor drag (§3.4) lumps its first-order effect, and
Faessler's thrust-with-horizontal-speed term k_h (below) the second.

### 3.3 Motors and ESCs

A DC motor per rotor (a BLDC under an open-loop duty ESC, the standard model):

- V_m = d · V_bus,  d = motor_out (the ESC's duty, idle included)
- V_m = R i + ω / K_v,  K_v in rad/s/V
- J_r ω̇ = k_t (i − i_0) − Q(ω, J),  k_t = 1 / K_v
- the bus current I_bus = Σ d_i i_i / η_esc + I_avionics

The spool-up lag, the voltage dependence and the thrust ceiling come out of these, not a fitted τ.
The ESC firmware (BLHeli_32, AM32, ...) and its demag and ramp limits are unknown: an open-loop duty
is assumed, and the hover and step fits (§6) say whether it holds.

### 3.4 Aerodynamics: one consistent level

- **Rotor drag** (Faessler, Franchi & Scaramuzza 2018, RA-L): F_drag,rotor = −R D Rᵀ v, D =
  diag(d_x, d_y, d_z), applied at the rotor plane (height h_r above the centre of mass, so it makes
  the flapping moment). It lumps induced drag and blade flapping; **there is no separate flapping
  or translational-lift term on top**. D scales with the rotors' mean speed (∝ ω/ω_hover, Kai et al.
  2017), the first-order physics of both effects.
- **Thrust with horizontal speed**: the collective thrust gains k_h (v_x² + v_y²) in the body
  frame (Faessler 2018, eq. 2). Not identifiable from PQ1's speeds: a literature range.
- **Body drag**: −½ ρ C_d A |v| v, the airframe and payload's quadratic drag. Not identifiable
  below ~3 m/s (Neel: linear and quadratic cannot be told apart at ≤ 2.5 m/s): a range.
- **Ground effect** per rotor: T_IGE / T_OGE = 1 / (1 − (R / 4z)²) (Cheeseman & Bennett 1955),
  with the multirotor correction of Sanchez-Cuevas, Heredia & Ollero 2017, clamped below z = R/2.
- **No NeuroBEM** (owner).

### 3.5 Battery

A two-branch Thevenin pack, 6S:

- V_bus = 6 · OCV(soc) − R_0 I_bus − v_1,  v̇_1 = (R_1 I_bus − v_1) / τ_1
- ṡoc = −I_bus / (3600 C_Ah)

OCV(soc) a standard LiPo curve (§6), anchored at 4.123 V/cell at rest (run 0090). SysID fit, a
cross-check (§6): R_0 0.061 Ω, R_1 0.035 Ω at τ 8-20 s, 35 takeoffs.

### 3.6 Contact

Alex's `QuadPlant::contact_gates` and the pad, kept, the strike radius from the arm and the prop
circle (§6).

## 4. The FC block: the real Betaflight 4.4.3, in lockstep

**Changed 2026-10-26 (owner):** the FC block is Betaflight's own flight code, not a hand-written
port of it. The Betaflight simulator is built a second way, in lockstep (`tools/betaflight/
build_sitl.sh --lockstep`, the change in `tools/betaflight/lockstep.patch`): each state packet is
one tick of the gyro at the drone's 8 kHz, the PID runs at its 4 kHz (the dump's
`pid_process_denom` 2; `sitl_setup.py --lockstep`), and the clock is the packets'. The run goes as
fast as plant and FC can (13x real time measured) and is the same every time. Only the flight
code's source of time changes; its pid, mixer, rc, imu and filters are the drone's, configured from
its dump. The real-time build stays, for the ROS graph (`fc:=betaflight`), which runs in real time.

What made it deterministic (each found by running it twice and finding the runs apart):

- the main loop reads each packet itself and runs the scheduler until a pass runs no task, then
  answers with the motors (no thread hand-off; the TCP thread stands aside once lockstep starts);
- the radio's and MSP's bytes: TCP is not ordered against the UDP packet, so the packet carries
  the bytes the simulator has sent on each serial port and the tick waits for them; the answer
  carries the bytes the SITL has sent, and the simulator reads up to them;
- the boot runs on the real clock, so at the first packet the gyro's deadline, every task's phase
  and the PID's every-other-tick count (`pidUpdateCounter`) start over, the clock goes on from the
  next whole 10 s, and the simulator sends nothing until the gyro has calibrated.

- the RPM filter's and the dynamic notch's rounds (a few notches retuned a loop) are counts from
  boot too, started over at the first packet.

And the drone's motor path and filters, which a SITL build leaves out:

- **DShot**, as the drone flies it: DSHOT300's endpoints and `dshot_idle_value`, with a SITL motor
  device whose duty is (value - 48) / 1999. Its bidirectional telemetry is the plant's rotor speeds
  from the packet, encoded as the ESC's 12-bit eRPM period and decoded by Betaflight's `dshot.c`
  (measured: 9785 rpm decoded for the plant's 9789, the encoding's quantisation). So the **RPM
  filter** (3 harmonics) and **dynamic idle** (29) run, and `sitl_setup.py --lockstep` keeps the
  dump's protocol, telemetry and idle (the real-time build's `min_throttle` emulation of the
  DShot idle is gone there: at the hover stick 0.215 DShot outputs 0.320, the emulation 0.357).
- **The dynamic notch** (4, Q 400, 60-500 Hz): 4.4's is a sliding DFT in plain C; the reason
  `common_post.h` gives for leaving it out of x86 builds (`arm_math.h`) is an earlier version's.

Of Gollum's dump only three hardware settings are refused now (`dshot_bitbang`, its timer,
`dshot_burst`); every setting that changes the flight is taken.

Gollum's values (PID profile 2, `8"`; rate profile 0; dump `2026-09-22_1_acclpf10`):

| Block | Settings (4.4.3 source) |
|---|---|
| 4.1 RC and throttle | RC smoothing on: setpoint 15 Hz, feedforward 15, throttle 10 (`rc.c`); `thr_mid` 54, `thr_expo` 68 (the LUT, `rc.c`); `thrust_linear` 40 (`mixer.c`); `dshot_idle_value` 550; `dyn_idle_min_rpm` 29, P/I/D 50 (`mixer.c`, needs RPM: model only); `motor_output_limit` 100; `throttle_boost` 5 at 15 Hz; `vbat_sag_compensation` 0 |
| 4.2 Control | `angle_level_strength` 50, `level_limit` 55 (`pid.c` ANGLE); P/I/D/F roll 40/50/48/108, pitch 54/68/61/146, yaw 80/55/0/280; `d_min` 43/53, `d_max_gain` 28, `d_max_advance` 20; TPA mode D, 80 % from 1300; anti-gravity 160 at 5 Hz; `iterm_relax` RP SETPOINT, cutoff 3; `iterm_windup` 85, `iterm_limit` 400; `pidsum_limit` 500 / 400 yaw; `yaw_lowpass_hz` 100; feedforward: averaging off, jitter 7, max rate limit 90 (whether 4.4.3 applies it in ANGLE: the simulator says); AIRMODE on (`feature AIRMODE`), start at 25 % throttle; mixer LEGACY, QUADX |
| Filters | gyro: hardware NORMAL, LPF1 PT1 dynamic 200-400 (expo 5), LPF2 PT1 400; D-term LPF1 PT1 dynamic 37-75, LPF2 PT1 75; dynamic notch 4 at Q 400, 60-500 Hz (model only); RPM filter 3 harmonics, Q 500, min 50 Hz, fade 50, LPF 150 (model only) |
| 4.3 Estimator | `imu.c` Mahony: `imu_dcm_kp` 2500, `imu_dcm_ki` 0, on the accelerometer through `acc_lpf_hz` 10 (PT2, `acceleration.c`), corrected only when the filtered magnitude is inside 0.9-1.1 g; `small_angle` 180 |
| 4.4 Scheduling | gyro 8 kHz, PID at 4 kHz (`pid_process_denom` 2); the serial task at 2000 Hz (`serial_update_rate_hz`), one MSP reply per tick |
| Battery | `vbat_display_lpf_period` 30, `vbat_sag_lpf_period` 150, `vbat_scale` 210; current ADC `ibata_scale` 132, offset -25000 |

The mixer's motor output goes out as DShot300; the ESC's duty is the plant's `motor_out` (§3.3).

## 5. Sensors, as the stack reads them

### 5.1 IMU chain

True specific force and body rate at the gyro's 8 kHz (the lockstep plant steps there), then
(`native/sim/sensors/imu.hpp`): scale and misalignment (identity unless calibrated), white noise
and bias random walk (the ICM-42688-P's datasheet densities by default), vibration (§5.2), the
chip's own anti-alias filter (258 Hz, Betaflight's `gyro_hardware_lpf` NORMAL); then Betaflight
itself quantises it (2048 counts a g, 16.4 a deg/s), filters it (§4) and estimates its attitude. **The noise is fitted as MSP reports it** -- after the FC's filters -- because that is
all the logs hold (`MSP_RAW_IMU`'s accelerometer is after `acc_lpf_hz`, its gyro after the gyro
filters).

### 5.1b The gyro the fusion reads (2026-11-22)

The chip model of §5.1 is the pad's: datasheet noise, 0.003 deg/s/sqrt(Hz). The real in-flight gyro is 5-10x noisier and has a scale error
and a drifting bias. `MspGyro` (`native/sim/sensors/imu.hpp`) adds them to the gyro `sim_node` hands Betaflight, so the FC's attitude and
`/fc/imu` (the FC's gyro as MSP reports it, which the fusion integrates) carry them as on the drone. Neel approved making it realistic (2026-11-22);
on by default for any plant file that carries the `imu_msp_gyro_*` keys (Gollum's), off in a file without them.

| Term | Model | Gollum value, source |
|---|---|---|
| vibration noise | white at the chip, density `d (omega/omega_hover)^2`; nothing on the pad | `d` fitted so the MSP gyro's robust first-difference density in the hover matches Gollum 0128/0130/0134/0135's (4.8e-4, 7.5e-4, 2.5e-4 rad/s/sqrt(Hz); `tools/sim_racing/gyro_density.py`) |
| scale error | per axis, uniform +-0.5 % a run | datasheet-sized estimate; the logs cannot resolve it (the yaw corrected over 360 deg of turning is +0.7 % / -0.3 %, inside the 2 deg bias error) |
| turn-on bias | per axis, N(0, 0.03 deg/s) a run | rms of the filter's seeded gyro mean over 15 real pad windows |
| bias walk | K sqrt(dt) a step, K = B sqrt(3 / tau) | Allan floor B 0.0011-0.0014 deg/s at 10-20 s (`calibration/gollum/2026-09-21_imu_static_180s.json`); `imu_msp_gyro_bias_walk_flight_dps` adds more with rotor activity |
| pad noise | the ARMED drone still on the ground only: white at the chip (so behind the FC's filters: the accelerometer's `acc_lpf_hz` 10), density floor + slope a per axis, in the gyro AND the accelerometer | the MSP gyro's sd per axis in ARMED_IDLE / RAMP on Gollum 0122, 0127, 0128, 0130, 0134, 0135: 0.14 0.27 0.40 / 1.05 1.15 0.44 deg/s (the gyro is not behind `acc_lpf_hz`; the acc_lpf-10 runs 0087-0099 show 0.2-0.6 / 1.4-2.6). The accelerometer's at `acc_lpf_hz` 10, the configuration simulated: Gollum 0087, 0088, 0090 (fit) 0.8 1.8 1.5 / 5.2 5.7 6.5 counts, held out 0091-0099 0.9 1.7 1.6 / 5.6 7.3 8.0; the simulator 2.4-2.9 / 6.5-8.3 (refitted 2026-11-22, see below) |

Deterministic for the run's seed on its own stream (the chip model's draws are untouched). Unit tests: `test_imu` (`MspGyro.*`).

**Why the pad noise is part of it (found 2026-11-22), and its accelerometer refit (same day).** With the turn-on bias and scale alone, 2 of 5 V3 course runs (25 deg tilt, camera
stage, 10 ms exposure) ended at the start of HOVER with "map fixes lost: no accepted sighting for 3.0 s", and 2 of 6 with the first pad-noise fit (0 of 5 without the model). That first fit took
its accelerometer target from 0122-0135, which flew `acc_lpf_hz` 100: 4.8 8.8 8.9 / 30 46 26 counts, nearly white at the 200 Hz poll (the sd of the sample-to-sample difference 1.4-1.8x the sd).
Applied at the chip, in front of the simulated FC's 10 Hz filter, matching that sd took 4-9x the noise the drone has at 10 Hz (0087-0099 above), and all of it under 10 Hz: on a pad the truth holds
rigid, the specific force wandered 10-24 counts over 0.125 s (the drone at 10 Hz: 3-7). Betaflight levelled onto it (FC 0.25 deg off the truth before the liftoff) and so did the ESKF through its pad ZUPT
(0.3-0.6 deg, the same in a replay of the run's IMU with no gate fixes: the fixes did not pull it), the liftoff tilted, the climb stalled at 0.7-0.8 m (vz down to -0.16 to -0.19 m/s) and overshot.
Refitted to the 10 Hz runs (accelerometer only), with the estimator's pad fixes of the same day (the lead `ESKF15_ACC_LAG_S` only from the liftoff, the at-rest test on the raw sample;
estimation.md): 0 of 6 runs lost gate 1 at HOVER, the ESKF 0.02-0.21 deg off the truth at the end of the pad, the truth's highest point 1.35-1.44 m against the 1.39 m hover, the longest gap
between accepted fixes from the takeoff to the course 0.06-0.50 s; with the old estimator on the refitted pad 1 of 3 (1.47 and 1.50 m, gaps 1.8 and 3.4 s). Every run, either way, still
pauses its climb at 0.8 m for 1-3 s; what then overshoots by 0.08 m or more loses V3's gate 1 at 25 deg (`rest-fix` pre-push note, 2026-11-22). At 10 Hz the at-rest flag (raw sample)
holds 0.5-2 s after ARM and drops at the RAMP; on 0087-0099 (47 Hz poll) it drops 0.02-0.16 s after ARM, is set 0-62 % of ARMED_IDLE and never in the RAMP.

### 5.2 Vibration

Not measurable from any log (no blackbox; the IMU polled at ~200 Hz; the accelerometer behind a
10 Hz filter; at hover the motor fundamental is ~125-150 Hz and the 3-blade pass ~370-450 Hz).
Its **shape** follows physics: per rotor, a sinusoid at the rotor's speed (imbalance) and at three
times it (blade pass), on the accelerometer and gyro, phase-random per rotor. Its **amplitude** is
the one free number per frequency family, fitted so that the FC's estimator (§4.3) reproduces the
observed level drift: FC attitude against the gyro's integral, at `acc_lpf_hz` 10 (0185: ~0.7°,
0.5 Hz low-passed) and at 100 (the 2-10° walk; 60-80 % of accelerometer samples outside the
0.9-1.1 g gate, PQ1 `FIELD_TRAPS.md` §11).

### 5.3 MSP polling

The stack's poller on the FC's serial task: one request, one reply per 0.5 ms tick, per-stream
rates (IMU ~189 Hz as measured, attitude 50, altitude 10, battery 2), the reply's latency, jitter
and dropped replies drawn from the measured distributions (`fc_imu.csv`, `fc_attitude.csv`
stamps: IMU interval std 3.35 ms, p99 16.3 ms on 0185). This is the causal latency that Neel's
44 ms stick delay stood in for; whatever remains after §3-§5 is the residual (§5.4).

### 5.4 Residual disturbance

Neel's OU mechanism (`disturbance.cpp`) for what the physics leaves: a body force and a level
drift, their σ and τ refitted on the residuals after §3-§5 on fit runs, not on the raw gap.

### 5.5 FC attitude, altitude, battery

- Attitude: §4.3's output in decidegrees (yaw in degrees), pitch nose-down positive.
- Altitude: the baro as the FC reports it (noise and lag fitted on the pad and in hover).
- Battery: the FC's voltage filter (`vbat_display_lpf_period` 30: ~0.33 Hz) and the current
  meter's sampling; the stack low-passes 2 s on top.

### 5.6 Camera timing

Exposure 22 ms before the stamp (`cam_dt_ms` −22); the capture-to-fix latency drawn from the
measured distribution (median 107 ms, p10-p90 93-140); frame drops; 30 fps. Image formation is
Neel's, later.

## 6. Parameters

Every value: its source (**measured**: run, method; **literature**: citation; **estimate**: why),
and a range. What §6.1 finds unidentifiable is drawn from its range in Monte Carlo.

**The prop.** Gollum's is the Master Airscrew 3MR 8x4.1 (3-blade, glass-fibre composite, 10.1 g).
Master Airscrew makes no 3-blade 8x4.5 (its MR 8x4.5 is 2-blade), and no C_T or C_P is published
for any Master Airscrew 3-blade 8" prop (UIUC volumes 1-4 have no 8" 3-blade of any brand). The
owner's "an 8x4.5 3-blade is close enough" is applied as: start from the nearest 3-blade 8" data
that exists, correct for pitch, and let Gollum's own hover narrow it.

| Data | C_T0 | C_P0 | Source |
|---|---|---|---|
| MA G/F 8x4, 2-blade | 0.092 at 6000 rpm | 0.037 | UIUC vol. 1 `magf_8x4_static_2891rd` (wind tunnel) |
| 3-blade / 2-blade, same blade | x1.29-1.33 | x1.37-1.45 | UIUC vol. 2, DA4022 and DA4052 9x6.75 |
| HQ 8x4x3 | 0.124-0.150 (0.140 at 13900 rpm) | 0.049-0.062 | Hobbywing 24 V pull test (manufacturer stand) |
| HQ 8x4.5x3 | 0.19-0.21 | 0.085-0.10 | the same PDF; +43 % over the 8x4x3, more than 0.5" of pitch explains (wide-chord blades): the upper bound |
| pitch 4.5 to 4.1 | x0.96 | x0.85-0.90 | APC Sport and E 8x4-8x6, UIUC vol. 1 |

So **C_T0 0.13 (range 0.11-0.19), C_P0 0.050 (0.040-0.085)**. At 1.745 kg (4.28 N a rotor) C_T0
0.12 / 0.15 / 0.17 means 7900 / 7100 / 6650 rpm in hover. The shape against J: the MA G/F 8x4's
wind-tunnel curve at 6005 rpm (UIUC `magf_8x4_2894rd_6005`, 17 points to J 0.603), normalised to
its static values at 6023 rpm (`magf_8x4_static_2891rd`: C_T 0.0916, C_P 0.0366): C_T/C_T0 0.90,
0.79, 0.65, 0.47, 0.35, 0.24, 0.10, 0.03 at J 0.114, 0.204, 0.297, 0.392, 0.450, 0.506, 0.568,
0.603, zero near J 0.61 (its P/D 0.50 is the 3MR's 0.51); C_P/C_P0 1.01, 1.01, 0.94, 0.82, 0.70,
0.57, 0.42, 0.32 (`sim/rotor.cpp`). A 3-blade's normalised C_T falls a little faster (DA4022:
0.62 against 0.64 of static at J 0.40).

| Parameter | Value | Range | Source | Fit? |
|---|---|---|---|---|
| mass | 1.745 kg | ±0.01 | **measured**: the owner's scale, 2026-10-18 | no |
| arm (centre to a motor) | 0.17 m | 0.15-0.20 | **estimate**: an 8" frame; measure from photos or the frame's model | no |
| rotor plane above the centre of mass, h_r | 0.03 m | 0.01-0.06 | **estimate** | MC |
| I_xx, I_yy, I_zz | 0.007, 0.009, 0.013 kg·m² | 0.005-0.015, 0.005-0.015, 0.010-0.030 | **estimate**: component build-up (4 x 73 g motor+prop at the arm, a 1.45 kg central box); RotorS Pelican (1.0 kg) 0.01/0.01/0.02 and PX4 Iris (1.5 kg) 0.029/0.029/0.055 bound it | the attitude response constrains I against torque only (§6.1) |
| prop diameter | 0.2032 m | — | **measured**: the prop (owner, 2026-10-25) | no |
| C_T0, C_P0, shape | 0.13, 0.050, above | 0.11-0.19, 0.040-0.085 | **literature**, above | C_T0 with K_v from the hover |
| rotor axial inertia J_r (prop + bell) | 2.5e-5 kg·m² | 1.8e-5 to 3.5e-5 | **estimate**: 8.5 g of blades as tapered rods to R 0.1016 m (2e-5) plus an 18-22 g bell at 15 mm (4-6e-6); a bifilar APC 12x3.8 + motor scaled by D⁵ gives 1.5e-5 (UMN) | MC |
| K_v | 1100 rpm/V | 1050-1150 | **measured** on Bilbo 0007 (props off): rpm / (V · duty) 1073-1135, p10-p90, 189 ESC samples; Bilbo 0015 1080-1123. Bilbo's motors are Gollum's (owner, 2026-10-26) | yes, with C_T0 |
| winding R (phase-to-phase) | 0.065 Ω | 0.048-0.080 | **literature**: 2806.5-2810 motors of 1100-1350 KV (T-Motor F100 2810 61 mΩ, 2807 66, F90 2806.5 76; Emax 2807 60; iFlight 2809 65, 2806.5 48.5; GEPRC 2806.5 58) | with the pack's sag |
| no-load current i_0 | 1.0 A | 0.9-1.5 | **literature**: the same datasheets, at 10 V | MC |
| ESC efficiency η | 0.95 | 0.90-0.98 | **estimate** | MC |
| avionics current (Jetson, FC, camera) | 1.0 A | 0.6-1.5 | **estimate**; measured on the pad, disarmed, from `fc_battery.csv` | measured |
| the FC's current meter scale | 1.0 | 0.7-1.3 | **estimate**: `ibata_scale` 132, never calibrated against a meter. At the nominal parameters the model hovers on 10.4 A where the logs read 16.7 A (49 runs): a meter reading high and C_P (or the motor's losses) being higher are confounded in the hover alone; the pack's sag on throttle steps (R_0 I) separates them | yes, with C_P0 |
| rotor drag d_x, d_y | 0.243 /s | 0.17-0.60 | **measured** (Neel, cross-check only): 16 runs 0123-0185, ≤ 2.5 m/s, p05-p95 0.166-0.279; **literature**: Faessler 2018 0.24-0.54 (610 g), Hattenberger 2022 0.26 (0.9 kg) | yes, ≤ 2.5 m/s |
| rotor drag d_z | 0 | 0-0.1 /s | **literature**: Faessler 2018 found a non-zero d_z did not help | MC |
| k_h | 0.009 /m | 0-0.01 | **literature**: Faessler 2018 | MC |
| body C_d·A | 0.025 m² | 0.015-0.040 | **estimate**: 0.015-0.03 m² frontal at C_d 1.0-1.3; Bauersfeld 2022's manufacturer areas (0.02-0.04 m², 0.8-0.9 kg) | MC (unidentifiable below 3 m/s) |
| ground effect | Cheeseman-Bennett per rotor, + Sanchez-Cuevas 2017's neighbour and body terms, K_b 2 | K_b 0-3 | **literature**; K_b from a reproduction of the paper (the original not read) | MC |
| air density ρ | 1.18 kg/m³ | 1.10-1.22 | **literature**: ISA near sea level, 15-30 °C | no |
| pack | 6S, 5.0 Ah | 4.5-5.0 Ah | **measured**: the charger note (PQ1 flight plans) | no |
| OCV(soc) | Bauersfeld 2022's polynomial, anchored at 4.123 V/cell at rest | ±0.02 V | **literature** + **measured** (run 0090) | no |
| R_0 (pack) | 0.061 Ω | 0.040-0.070 | **measured** (Neel, cross-check): fast branch, 35 takeoffs, 0.052-0.068; **literature**: 3-8 mΩ/cell new | yes, takeoffs |
| R_1, τ_1 | 0.035 Ω, 12 s | 0.01-0.05 Ω, 3-30 s | **measured** (Neel): τ 8-20 s; **literature**: Bauersfeld τ 3.3 s | yes (§6.2: R_1 0.061, above this range; τ_1 not) |
| strike radius | arm + D/2 = 0.27 m | 0.25-0.30 | from the arm and the prop | no |
| IMU noise, bias walk | per axis, from Allan variance | — | **measured**: rest segments, as MSP reports them (§5.1); Neel's 0185 band fit (gyro 6.4/3.8/2.7, accel 5/5/2.7 counts) a cross-check | yes |
| vibration amplitudes | per family (1x, 3x rotor speed) | — | **fitted** to the IMU's noise at acc_lpf 100 (§6.2; the level drift first, §5.2) | yes |
| MSP link | IMU ~189 Hz, interval std 3.35 ms, p99 16.3 ms; dropped replies | — | **measured**: `fc_imu.csv` stamps (0185); refitted per configuration (serial 100 vs 2000 Hz) | measured |
| camera timing | −22 ms exposure; capture-to-fix median 107 ms, p10-p90 93-140 | — | **measured** | measured |
| FC | §4's table | — | **measured**: the dump each run flew (`tools/sysid/manifest.py`) | no |

The FC configuration is not one dump: Gollum flew three (§7.1), differing in `acc_lpf_hz` (10 /
100), `serial_update_rate_hz` (100 / 2000) and the accelerometer's trims. Neel's numbers (linear
drag 0.243, thrust exponent 2.0, r_int, ANGLE lag 0.17 s, dead time 82-84 ms) are cross-checks
the fit is compared against, never inputs.

### 6.1 Identifiability (before fitting)

Per log type the Fisher information of the observables (§7) in the parameters, from the model's
sensitivities: a parameter is fitted only where its information is above the prior's. Expected,
to be confirmed: thrust over mass, the motor chain (K_v, R with the pack's sag), D (≤ 2.5 m/s),
the closed-loop attitude response, the noise as MSP reports it and the vibration amplitude through
its drift are identifiable; inertia apart from the torque coefficients (no blackbox), body drag
and k_h (PQ1's speeds) and the vibration spectrum are not.

### 6.2 The fits (2026-10-26)

**Gollum's airframes.** Some tests flew longer legs without the pool-noodle landing gear, then the
noodles went on (they protected the Jetson, blocked some of the rotors' downwash and stiffened the
frame), then came off for the finals build (the owner, 2026-10-26). A run's airframe is read from
two signals, not its date: the lateral vibration above 5 Hz at acc_lpf 100 (MSP counts, HOVER and
COURSE) and the stick x V its hover needs.

| Runs | Lateral vibration | stick x V | Effective C_T0 | Airframe |
|---|---|---|---|---|
| 0105-0135 (09-19) | 55-90 | 5.27-5.45 | 0.118-0.124 | the noodles |
| 0136-0141 (09-20 afternoon) | 240-270 | 5.42 | 0.115 | no noodles, yet the noodles' thrust (the longer legs? not confirmed) |
| 0154 onward (09-20 evening on) | 150-240 | 4.77-4.95 | 0.137-0.146 | no noodles: the finals build |

0087-0099 (09-18, acc_lpf 10, so no vibration reading) hover on the noodle runs' stick x V; their
airframe is unrecorded. The noodles cut the lateral vibration about 3x and, like whatever 0136-0141
carried, cost about 14 % of the effective thrust; C_P0 x s reads the same on both (0.071-0.078).
Every fit below is on the finals build and scored on 0185 (§7.1's split, redrawn: the finals
build's runs 0154-0182 fit, 0185 held out).

Within the finals build the hover splits once more. The four 29-32 s hovers of 0154-0160 (09-20
evening, about 1450 samples each) read C_T0 0.144-0.146 and hold stick x V 4.77-4.86 from their
first second; 0166/0167 (boot 21, hovers of 1-2 s) read 0.138-0.140, and 0185 (09-22) 0.137.
Ground effect (1.1 m against 1.4 m, z/R 11), the hover's acceleration (under 0.2 % of g) and the
voltage (21.8-23.9 V within 0154-0160 alike) do not explain it. Taken as day-to-day spread (a
different pack or charge; the team's view, 2026-10-26), not modelled: it sits inside the fit's
± 5 %. The plant keeps 0166/0167's value, the boot nearest the finals'.

| Parameter | Result | How | Identifiable? |
|---|---|---|---|
| rotor drag d_x | **0.255 +- 0.007 /s** (0167, 0169, 0182, the finals build's course runs; 0164 left out, its ESKF ran 18 m off in the takeoff); held-out 0185 0.270 (+6 %); the noodle runs 0109-0133 0.239; Neel 0.243 | `fit_drag`: body x/y specific force against the ESKF's body velocity, an intercept per run (bias, the board's tilt), runs weighted by information, a jackknife over runs | yes |
| d_y | 0.192 +- 0.079 (the same runs, little lateral motion; 0185 0.238); set equal to d_x (a quad's rotor drag is the same both ways in the rotor plane) | the same | weakly |
| K_v sqrt(C_T0) | **401 +- 6** (0166/0167); about 410 on 0154-0160 (above); 380 +- 3 (the noodles) | `fit_hover`: each hover's duty (the stick through Betaflight's throttle chain, measured on the lockstep FC with `lockstep_fly --hold`: 0.215 -> 0.320) against omega_h / K_v + i R | yes: the combination |
| C_T0 | **0.139 +- 0.007** (0166, 0167; K_v's 2.3 % carried twice); 0154-0160 0.144-0.146 (above); held-out 0185 0.137 | with K_v 1104 +- 25 (Bilbo 0007, the same motors) | through K_v |
| C_P0 x s | **0.072 +- 0.001** (0166/0167); 0185 0.073 | the hover current through the motor model, s the FC meter's scale | the product only |
| C_P0, s | C_P0 0.0666, s 1.08: split at a figure of merit 0.55 (literature 0.5-0.6 for small 3-blade props); s 0.9-1.3 carries C_P0 0.080-0.055 | a prior | no: Monte Carlo |
| I_xx, I_yy | flat: +-25 % moves the attitude replay's cost under 0.3 %, its curvature at the noise | `fit_attitude`: 0166/0167's sticks through the lockstep FC, Nelder-Mead on the log | **no** (Betaflight's loop dominates; no blackbox): their priors, Monte Carlo |
| gyro noise | **0.0031-0.0032 deg/s/sqrt(Hz)** (datasheet 0.0028); MSP sd on 0184's pad 0.58-0.63 counts, the model 0.51-0.56; held-out 0185 0.57-0.61 (ratio 0.93) | `fit_imu_noise`: the pad, as MSP reports it, through Betaflight's filters | yes |
| accelerometer noise | the datasheet's 6.9e-4 m/s^2/sqrt(Hz) kept: at rest behind acc_lpf 10 Hz its sd is under a count, quantisation's, and 0184 and 0185 disagree (0.32 / 0.05 on y) | the same | **no** at 10 Hz |
| vibration (imbalance family) | **5.6, 4.7, 2.7 m/s^2** (x, y, z) at the hover's speed: the drone shakes more sideways than up and down (MSP 1-95 Hz RMS in HOVER at acc_lpf 100: 127 / 110 / 61 counts). Held out at acc_lpf 10 (0185): 4.0 / 4.8 / 4.9 counts against the drone's 6.2 / 5.0 / 4.3 (the earlier 4, 4, 8: 2.9 / 4.1 / **12.3**) | `score_imu.py --fit` on 0154-0160, 0166, 0167: the replay at none and at a trial amplitude, each axis scaled to the drone's (the vibration adds to the motion in quadrature). Only the 1-95 Hz total: at 100 Hz the rotor's tone (about 123 Hz) aliases in the 200 Hz poll, spread over every band by the drone's jitter and four rotor speeds, into one by the simulator's exact poll | yes, at 100 Hz |
| pack R_0, R_1 | **0.062 / 0.061 ohm** at tau_1 15 s (0154-0160, 0166, 0167, 0182): 0.044-0.068 / 0.060-0.073 over tau_1 3-30 s; voltage RMS 0.05-0.21 V per run (Neel's 0.061 / 0.035: 0.07-0.44); held-out 0185 **0.099 V** (Neel's: 0.363) | `fit_pack.py`: the pack driven by each run's logged current (over the meter's scale) against its voltage, from rest before the arm; R_0, R_1 least squares at each tau_1 | R_0 and R_1 yes; tau_1 **no** (flights of 13-47 s: the residual is flat over 3-30 s), Neel's 8-20 s kept; C the charger's 5.0 Ah |
| rotor drag d_z | **0** (the rotor curve's own vertical damping only): on the fit runs' short horizon (below, I) vertical speed at 1 s pools to 0.153 m/s at 0, 0.162 at 0.25, 0.182 at 0.5 | `score_horizon.py` on 0154-0167, each run on its own hover C_T0 (a trim, so the thrust's spread is not read as damping) | yes: none wanted |

**The level drift at 10 Hz (postdiction, threshold H) comes out with nothing fitted:** 0185's
logged FC-ESKF drift is 0.77 / 0.70 deg; the simulator's Betaflight-truth drift on 0185's sticks is
0.82 / 0.69 deg at every vibration amplitude (0-16 m/s^2). At acc_lpf 10 the drift is the
estimator pulled level by the manoeuvres' accelerations, which the real Betaflight's `imu.c` on
the plant reproduces; vibration only matters through a 100 Hz filter.

**The level walk at 100 Hz (postdiction 1) is the finals build's** (0154-0160 carry no noodles), so
it is this model's to reproduce. `tools/sysid/score_walk.py` measures it as FIELD_TRAPS §11 did:
the FC's attitude less the gyro integrated from the pad, from the start of TAKEOFF, against the
lockstep Betaflight's less the plant's truth on the same sticks. At the end of the 29-32 s hovers the
logs read +2.4 / −5.0 (0154), +5.1 / +2.7 (0155), **+6.3 / +1.2 (0159)** and +3.2 / +0.4 deg (0160),
roll / pitch, nose-up +: every run walks in roll, the same way. The simulator walks under 1 deg at
A 0-4 m/s^2, 1-4 deg at 8, 4-7 at 10-12 (two seeds of three; the third 11-15) and 7-33 at 16. The
size comes out at A 8-10; the direction does not: the simulator walks in pitch, its sign set by the
seed (each rotor's phase), where the drone walked in roll every time. The gate passes samples by
their filtered magnitude, so the walk follows how each rotor's lateral and vertical shaking line up;
the model draws that from the phases, the airframe fixes it. A per-rotor direction would be one
more parameter per rotor, with nothing to fit it on but these four runs.

The walk's size and the IMU's noise do not agree on one amplitude. The plant file first took A 8
(4, 4, 8) from the walk; that is 2.6x the drone's vertical noise at acc_lpf 10 (0185: 13.2 counts
against 5.1), and in Gazebo it moved the ESKF's height on the gates' fixes (its position against its
own velocity: sd 0.12-0.19 m/s, against 0.07-0.10 at 2, 2, 4) and struck a bar on 2 of 5 runs. The
noise is measured directly and is what the finals' 10 Hz filter passes to the ESKF, so the plant file
takes the noise's fit (above): 5 of 5 clean in Gazebo, sd 0.065-0.091 m/s. At it the 100 Hz walk
comes out at 5-15 deg in 30 s (seeds 1-3; seed 2 −13 to −15 in pitch every run), against the logs'
3-6: about twice the size, the axis still the seed's.

## 7. Acceptance: metrics and thresholds, fixed now

### 7.1 Which runs

A fit and its score never share a session or an FC configuration. A session is a board boot
(`tools/sysid/manifest.py`: the board has no clock, so a run that starts earlier on the monotonic
clock than the one before is a new boot). FC configurations, from the dump each run read:
`2026-09-19_3_acclpf100` (evening 09-18 to 09-21) and `2026-09-22_1_acclpf10` (09-22, PQ1).

Gollum's runs (`tools/sysid/manifest_gollum.csv`, 127 folders, 24 boots; 54 reached TAKEOFF):

| Dump | `acc_lpf_hz` | serial | Flown runs (TAKEOFF reached) | Boots |
|---|---|---|---|---|
| `2026-09-18_1_mask15_all_sticks` | 10 | 100 Hz | 0087-0099 (10) | 6, 7 |
| `2026-09-19_3_acclpf100` | 100 | 2000 Hz | 0101-0168 (38) | 8-21 |
| `2026-09-21_1_mask15_after_recal` | not found | not found | 0180, 0181 | 22 |
| `2026-09-22_1_acclpf10` | 10 | 2000 Hz | 0185 | (no boot stamp in its log) |
| none recorded | — | — | 0116, 0169, 0182 | — |

The dumps are read where they are (this repo's `onboard/fc_config/gollum/` and the PQ1 repo's
`jetson-mirror/target/gollum/fc_config/gollum/`, `manifest.py --fc-config`); the two older ones
are not copied here, since they carry the radio's bind phrases. The split, by boot and
configuration:

- **Fit:** boot 6 (0087-0090; 10 Hz, serial 100) and boots 8-17 (0101-0139; 100 Hz).
- **Held out:** boot 7 (0091-0099; 10 Hz, serial 100); boots 18-21 (0141, 0154-0168; 100 Hz); **0185**
  (10 Hz, serial 2000, PQ1: the only run at the configuration the finals will fly). 0180-0182
  (configuration not found) are reported apart.
- Link timing is fitted on serial-2000 runs only (boots 8-17) and scored on boots 18-21 and 0185.
- The vibration amplitude is fitted on the IMU's noise at 100 Hz (0154-0167) and scored on 0185's
  at 10 Hz: one amplitude has to explain both, a postdiction across configurations (it does on the
  totals; the 100 Hz walk it overpredicts about 2x, postdiction 1).
- The piloted runs 0076-0086 (boots 4-5, sysid logger, no dump recorded; the most aggressive) fit
  the attitude response and drag only, never a held-out score.
- **Redrawn by airframe (§6.2, 2026-10-26):** the logs hold more than one airframe, so the split
  above is by airframe first. The finals build (no noodles, 0154 onward) fits on its own runs
  (0154-0182, boots 18-22) and scores on 0185; the noodle runs (0105-0135) and the runs of
  unconfirmed airframe (0087-0099, 0136-0141) are neither fitted nor scored.
- **Frodo is a held-out second airframe**: the same motors and props (owner, 2026-10-26), its own
  mass, FC dump and configuration. Its runs are scored, never fitted; its mass is a measurement
  still owed (until then a range).

### 7.2 Metrics and thresholds

Each threshold is a rule fixed now; the held-out runs' numbers are measured by the scoring tool,
not chosen.

| # | Metric | How measured | Pass |
|---|---|---|---|
| A | Hover throttle against voltage | the sim's hover stick at 23.2 V; its exponent over 22-25 V | throttle within ±0.010 of 0.215; exponent within 0.99 ± 0.15; hover current within ±15 % of 16.7 A (49 runs) |
| B | Attitude response | stick to FC attitude, per held-out run: g·e^(−2πifT_d)/(1 + 2πifτ), 0.25-3 Hz (Neel's method), the sim fed the run's sticks | T_d within ±10 ms, g within ±0.05, τ within ±20 % of the run's, on ≥ 80 % of held-out runs |
| C | Stick replay, open loop (0185) | `tools/betaflight/replay_sticks.py`, the new plant under the Betaflight simulator | p90 ≤ 0.30° roll and pitch, correlation ≥ 0.89 / 0.95 (today: 0.28 / 0.27°, 0.897 / 0.951 on Alex's plant) |
| D | The lockstep FC | the same script twice; the 0185 stick replay | bit-identical runs; the replay within C (the FC is Betaflight's own code, so no model of it is scored) |
| E | IMU as MSP reports it | band RMS per axis, 1-10, 10-30, 30-95 Hz, on the pad (disarmed) and in HOVER | sim / real in [0.8, 1.25] for every band and axis |
| F | Link timing | IMU reply intervals | mean within ±3 %; std and p99 within x/÷1.3 |
| G | Disturbance, closed loop | HOVER and COURSE: height-error std, cross-track std, accel z 1-3 Hz RMS, accel x/y 1-10 Hz RMS, the vertical integrator's mean and std, throttle std; the sim's Monte Carlo (≥ 20 draws over §6's ranges) against each held-out run | the real value inside the sim's p5-p95 for ≥ 80 % of (statistic, run) pairs; median abs(log2(sim/real)) ≤ 0.2 |
| H | Level drift | FC attitude minus the ESKF's (0.5 Hz low-pass), σ over HOVER and COURSE; the accelerometer samples inside the 0.9-1.1 g gate | σ sim / real in [0.67, 1.5] at 10 Hz and at 100 Hz; at 100 Hz 20-40 % of samples inside the gate, at 10 Hz ≥ 90 % |
| I | Short-horizon error | from each logged state on held-out runs, the logged sticks through FC + plant for 0.5, 1 and 2 s | at 1 s: attitude RMS ≤ 1.0° and skill ≥ 0.5 against holding the state; vertical speed RMS ≤ 0.15 m/s and skill ≥ 0.3; accel z (0-10 Hz) RMS ≤ 0.5 m/s² |
| J | Closed loop against 0185 | Gazebo, 0185's settings (the `pq1` course law), Monte Carlo ≥ 20 draws; Neel's 109 statistics | 0185 inside the sim's p5-p95 for ≥ 80 % of them (Neel's disturbance set: 51 of 109) |

### 7.3 Known real outcomes the simulator must reproduce

The simulator's job is to predict what the drone will do; first it must get right what the drone
did. Each of these comes out of the model with nothing fitted to it directly.

1. **The level walk at `acc_lpf_hz` 100**: 2-10° within 30 s of hover (Gollum 0148 +0.8° to 0159
   +6.1° of roll; PQ1 `FIELD_TRAPS.md` §11), 60-80 % of accelerometer samples rejected; and at 10 Hz
   no walk (≤ 1°, ~97 % accepted, Frodo 0035).
2. **Hover**: throttle 0.215 at 23.2 V, scaling as 1/V (exponent 0.99 over 46 runs), 16.7 A.
3. **The attitude loop's dead time**: 82 ms on 0185, 76-96 over eight runs (Neel; re-verified on the
   held-out runs), emerging from the FC's filters, its PID, the MSP link and the motors, with no
   stick-delay term.
4. **The vertical push**: the course law's vertical integrator holds 0.08-0.39 m/s² (0185: 0.19),
   ~2 % more thrust than the stack's map assumes, emerging from the rotor and battery model.
5. **0185 through gate 9**: 0185 passed gate 9t and 9b on the first lap (the nose handed 9t to 10 to
   9b to 10, 184-199 s) and flew to crossing 16, s 181.6 m, when its log ended (195.6 m in 137.5 s
   as the team reported). The closed-loop Monte Carlo at 0185's settings passes gate 9 in at least
   half its draws, where Neel's simulator failed there every time.
6. **The stick replay**: 0185's open-loop attitude at least as close as the Betaflight simulator on
   Alex's plant (C above).

### 7.4 The scores (2026-10-26)

The finals airframe (no noodles, 0154 onward, §6.2), `tools/ros2/plant/gollum_plant.yaml` (fitted on
the finals build's own runs), the lockstep Betaflight on 0185's own dump, scored on 0185, the one
held-out run at the finals' configuration. 0185 is a single run, so "≥ 80 % of held-out runs" (B)
reads as 0185 alone; the finals build's other runs are fit runs (§6.2).

**The sticks reach the FC 32 ms after the stack logs them.** `cmd.csv` is stamped at the start of
the control tick; the command goes out later in the tick, the RC thread sends the latest at 100 Hz
(`onboard/msp/msp_rc.py`), and Betaflight takes it at the next receiver frame.
Betaflight's own RC channels (`fc_rc.csv`, MSP_RC) trail the logged roll and pitch by 43.5 / 42.0
ms; the same fit on the simulator's MSP_RC with no delay gives 9.0 / 9.5 ms (the fit's own lag
and the simulated receiver), and the poll's reply takes 1.4 ms (`fc_imu.csv`). That leaves 32 ms,
measured, not fitted (`tools/sysid/fit_stick_delay.py`). The open-loop replays below play each
command that late (`lockstep_fly --stick-delay-s 0.032`). Without it the simulated attitude loop is
28 ms early (T_d 55 / 53 ms); the delay was in the stack all along, not in the airframe. Doubling
the rotor inertia moves T_d by under 1 ms: Betaflight's loop absorbs the motors' lag. In the closed
loop the stack itself runs and carries its own delay.

| # | Measured on 0185 | Verdict |
|---|---|---|
| A | `fit_hover --predict` on the plant file through the measured throttle chain: stick 0.2099 at 23.2 V, 0.2041 at 23.89 V (0185: 0.2071), exponent **0.997** over 22-25 V; FC meter 13.0 A at 23.89 V (0185: 13.3). In Gazebo the stack's HOVER held 0.2056 at 23.73 V, 13.2 A: the closed loop finds the static prediction | **pass** on the finals airframe: throttle within 0.003 and current within 3 % of 0185, exponent within 0.007. The targets as written (0.215 at 23.2 V, 16.7 A over 49 runs) are the earlier airframes' (§6.2: the noodle runs and 0136-0141 read C_T0 0.115-0.124 and 16.5-17.3 A on `fit_hover`); this plant gives 0.210 and 13.4 A there, as it should |
| B | `tools/sysid/score_response.py`, 0.25-3 Hz, the gate-9 upset masked: the drone T_d 83.0 / 80.0 ms, tau 133 / 135 ms, g 48.8 / 48.7 deg per unit stick (roll / pitch); the simulator 87.0 / 85.0 ms, 140 / 143 ms, 49.0 / 49.2 | **pass**: T_d +4 / +5 ms, tau +6 %, g +0.4 / +0.9 % |
| C | `replay_sticks.py --lockstep --plant gollum_plant.yaml --fly-arg=--stick-delay-s=0.032`: p90 **0.19 / 0.22 deg**, correlation 0.897 / 0.951 (nominal plant: 0.19 / 0.22). Without the delay 0.33 / 0.34; Alex's plant under the real-time SITL 0.29 / 0.27 (re-run today) | **pass** |
| D | six lockstep runs of one script bit-identical (§4); the replay within C | **pass** |
| E | `tools/sysid/score_imu.py` on 0185 (HOVER, 3.5 s): accelerometer x / y / z 1-95 Hz 4.0 / 4.8 / 4.9 counts against 6.2 / 5.0 / 4.3; by band the sideways 1-30 Hz is 0.04-0.08 of the drone's (2-4 counts the model has nothing for) and the gyro's 30-95 Hz 0.12-0.44 (no gyro vibration in the plant file); the gyro's 1-10 Hz 0.94-1.30. On the pad: the gyro at 0.93 (§6.2) | **fail** (the bands; the totals within 0.65-1.14) |
| F | MSP's reply 1.4 ms median, p99 11.3 ms on 0185; the lockstep replay's MSP has no link | not scored |
| G | needs the closed-loop Monte Carlo | not scored |
| H | 0185's FC-ESKF drift 0.77 / 0.70 deg, the simulator's 0.82 / 0.69 (§6.2) | **pass** at 10 Hz (ratio 1.06 / 0.99); at 100 Hz see postdiction 1 |
| I | `tools/sysid/score_horizon.py --stick-delay-s 0.032`, an anchor every 2.5 s (64 scored; the one at 86 s left out, the gate-9 upset: 47 deg of roll on no roll stick). At 1 s: attitude **0.14 deg** RMS against 4.1 holding it (skill 0.97); accel z 0-10 Hz **0.33 m/s^2**; vertical speed **0.192 m/s** against 0.150 holding it (skill −0.28). The pack starts at 0185's own resting voltage (before 2026-10-26 at run 0090's, 0.4 V low, which hid half the miss: 0.154) | **attitude and acceleration pass; vertical speed fails** (0.192 > 0.15, skill −0.28 < 0.3) |
| J | Neel's 109 statistics at 0185's settings, Monte Carlo | not scored |

**What I's vertical miss is made of.** The plant climbs on the logged sticks where the drone did
not. Three things were in it, two of them the replay's and one the plant's:
- **The pack's start.** Every replay started at run 0090's resting cell voltage, 4.123 V; 0185
  rested at 4.190 (0154 and 0155 at 3.89 and 3.84). Replays now start at their run's own
  (`lockstep_fly --cell-v-rest`, `replay_sticks.cell_v_rest`: the FC's voltage before the arm plus
  the avionics' load through R_0 + R_1). On 0185 the old start was 0.4 V low and offset the plant's
  extra thrust; corrected, vertical speed read 0.364 m/s on the old pack.
- **The pack's sag.** With Neel's R_1 0.035 the plant's voltage fell 0.35 V less than 0185's in
  the first 30 s and stayed that much high. `fit_pack.py` on the fit runs gives R_1 0.061 (§6.2);
  held out, 0185's voltage RMS goes from 0.363 to 0.099 V, and vertical speed to 0.192 m/s.
- **The anchors on the pad** (the scorer's): 0154 spooled up for 9.5 s on low stick, so its first
  anchors compared a drone on its legs with a plant falling from 1000 m (2.2 m/s at 1 s).
  `score_horizon.py --pad-m 0.2` leaves out an anchor that starts under 0.2 m; 0185 has none.
What is left is the hover fit's held-out error: 0185 hovered on a C_T0 of 0.137 against the 0.139
fitted on 0166/0167, 1.4 % less thrust, inside the fit's ± 5 %. As a diagnostic only (fitting on the
scored run), 0.137 gives 0.109 m/s, skill 0.27. Vertical damping is not it: d_z 0.25 and 0.5 make
the fit runs worse (0.162, 0.182 against 0.153 m/s pooled, §6.2), and the rotor curve's own
(the UIUC 2-blade 8x4 near J 0, about 0.33 /s) stays the plant's. The fit runs themselves pass at
0.09-0.13 m/s (0154-0160) and miss at 0.21-0.22 (0166/0167, hovers of 1-2 s, the course's climbs).

**The postdictions (§7.3).**
1. Level walk: at 10 Hz none (H passes). At 100 Hz (§6.2, `score_walk.py`, 0154-0160) the drone
   walked 3-6 deg in 30 s, in roll every run. At the vibration the IMU's noise gives (5.6, 4.7, 2.7)
   the simulator walks 5-15 deg, mostly in pitch, its sign by seed; the logs' size needs about
   A 8-10 on the old split, which is 2.6x the drone's noise at 10 Hz. **Partly reproduced** (about
   2x the size, not the axis).
2. Hover: as A. The 1/V law holds (exponent 0.994 against 0.99), from the motor and pack models.
3. Dead time: **87 / 85 ms against 83 / 80**, from Betaflight's filters, PID, the motors and the
   stack's measured 32 ms, with no stick-delay term fitted (Neel's simulator: 40 ms).
4. Vertical push: the course law's vertical integrator held **0.28 m/s^2** in the Gazebo course
   segment, against 0.08-0.39 on the drone (0185 0.195; Neel's simulator 0.02). That was 16 s on
   the gazebo profile, not 0185's settings (J's run).
5. Gate 9: needs J's Monte Carlo at 0185's settings. Not run.
6. Stick replay: as C, closer than the Betaflight simulator on Alex's plant.

**Deferred**, so the list is complete: J and G (the closed-loop Monte Carlo at 0185's settings,
Neel's 109 statistics, gate 9); E in HOVER; F and the camera's timing in the graph (§5.3, §5.6:
the stack's link and the capture-to-fix latency are not modelled in `sim_node` yet); Neel's
image formation (the owner: later); Frodo as the second held-out airframe (its mass owed).
QuadPlant stays: the regression cases and `fc:=model` use it.

## 8. Tests

- Analytic, per module (gtest, `ros2_ws/src/aigp_core/test/`): hover equilibrium (thrust = weight
  at the solved ω; current and voltage consistent); a free body conserves energy and angular
  momentum with the rotors off; a spinning rotor's gyroscopic precession matches J_r ω × Ω; the
  motor's step response matches its closed-form time constant J_r R K_v² (linearised); momentum
  theory's climb thrust matches the closed form; the battery's step matches R_0 + R_1(1 − e^(−t/τ_1));
  Cheeseman-Bennett at z = R; the drag's terminal velocity at a fixed tilt.
- A deliberately broken variant per module that its test must catch, where a silent error is
  plausible: a rotor's spin sign, the IMU axis map, the pitch sign at MSP, the throttle chain's
  order (curve before thrust_linear), the drag's frame (world instead of body).
- External references: the rigid body and rotors against RotorPy trajectories (generated once
  outside the repo, committed as CSV fixtures); the FC block against the Betaflight simulator on
  recorded inputs (0185's sticks; hover; steps).
- The flight stack untouched: `tools/replay/run.py check --native-all`, every case SAME.

## 9. Files

New: `native/sim/{rigid_body,rotor,motor,battery,aero}.{hpp,cpp}`, `native/sim/fc/*`,
`native/sim/sensors/*`, `tools/sysid/*` (the fits C++; `manifest.py` and the scorers
`score_response.py`, `score_horizon.py`, `score_walk.py`, `score_imu.py`, `fit_stick_delay.py`, `fit_pack.py` read CSVs and run the binaries, so
they are Python), `tools/betaflight/dshot.patch`, this page. Modified: `sim_node.cpp`, `aigp_core/CMakeLists.txt`, `tools/ros2/bundle.py`,
`tools/ros2/plant/gollum.yaml`. Reused: `QuadPlant::contact_gates`, `tools/betaflight/*`,
`bf_sitl.*`, `ctl::bf` (after its check), `onboard/export_aigplog.py`, `onboard/fc_config/gollum/`,
`tools/replay/run.py`.
