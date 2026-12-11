# The flight sequence

`onboard/start_sequence.py` is a phase machine. Every phase change is an `event` record in the
run and a line on the console; every control tick is a `cmd` record. This page is the course
run's path through it (`--law course`, the default since 2026-09-24), from the process start to
the closed run. The code's own list of phases, the single-gate and circle laws included, is the
module docstring.

!!! danger "Who is in charge"
    The pilot is, at every moment. The code never raises ARM and owns no switch. The pilot's
    **ARM switch (AUX1) is the kill**; the **override switch (AUX5) is the "go"**, and flipping
    it off hands the sticks back at once. Nothing is sent until PREFLIGHT's verdict passes, so
    the override switch does nothing while the Jetson is not ready.

## The course run

```mermaid
stateDiagram-v2
    direction TB
    [*] --> PREFLIGHT
    PREFLIGHT --> MANUAL: armed before READY
    PREFLIGHT --> WAIT_ARM: READY: every hard check passes<br/>(re-evaluated until then)
    WAIT_ARM --> PREFLIGHT: tilted, battery low<br/>or GSC's own process ended
    WAIT_ARM --> ARMED_IDLE: pilot arms<br/>(the run folder opens)
    ARMED_IDLE --> Engaged: override on and held,<br/>on the pad, level, ANGLE
    state Engaged {
        direction TB
        RAMP --> TAKEOFF
        TAKEOFF --> HOVER: at hover altitude, still
        HOVER --> COURSE: hover time held, still
        COURSE --> LAND: the stop gate,<br/>or a watchdog
    }
    Engaged --> HANDBACK: override off
    Engaged --> SETTLE: touchdown
    SETTLE --> WAIT_DISARM: throttle at idle
    WAIT_DISARM --> WAIT_CLOSE: pilot disarms
    HANDBACK --> WAIT_CLOSE: pilot disarms
    WAIT_CLOSE --> DONE: the run closes
    MANUAL --> [*]: pilot disarms
    DONE --> [*]
```

| Phase | What happens | Leaves when |
|---|---|---|
| **BOOT_ARMED** | the FC was already armed when the process started (a restart mid-flight): nothing is sent | the pilot disarms |
| **PREFLIGHT** | disarmed, nothing sent: the **ready verdict**, re-evaluated every `--preflight-every-s` until every hard check passes (below) | READY → WAIT_ARM. Armed before READY → MANUAL (the course law needs the at-rest seed) |
| **MANUAL** | a manual flight: logged as `NNNN_manual`, never engaged | the pilot disarms; the run closes `--stop-delay-s` later |
| **WAIT_ARM** | ready: the idle frame streams (throttle minimum), the pilot arms. Moving the drone is a note; tilting it past `--level-tol-deg`, a low battery or a `gsc_node` that has ended goes back to PREFLIGHT | the pilot arms: the run folder `NNNN_auto` opens with the pre-roll |
| **ARMED_IDLE** | armed at idle, on the pad; the ESKF's ZUPT runs until TAKEOFF | a rising edge of the override switch held `--engage-hold-s`, with the FC echoing the MSP sticks, the drone on the pad and level, ANGLE active and the battery fine; otherwise a `FAIL not engaging: ...` naming why (flip override off and on to retry) |
| **RAMP** | throttle ramps from idle to `liftoff_throttle`. With `--camera-pitch pad` (the default) the ramp waits at idle, on the pad, until the camera pitch is measured from gate 1 | the ramp is done |
| **TAKEOFF** | the altitude reference rises to `--hover-alt` (1.35 m, the openings' centre) at `--climb-mps`. At liftoff the ESKF's levelling closes (from here the specific force is thrust) | at the top, within 0.15 m and still → HOVER. No liftoff by the timeout → SETTLE; an overshoot of 1 m or a 1 m tracking error → LAND |
| **HOVER** | hold at `--hover-alt` for `--hover-s` (4 s) | settled (or `--hover-timeout-s`) → COURSE |
| **COURSE** | the PQ1 spline from the hover point: `geo_tracker` on `course_path` (an approach joined onto the race path) at `--course-cruise` (1.5 m/s), the yaw law `handoff` putting the nose on the gate ahead ([Mapping and guidance](mapping-guidance.md)) | the stop (`course_gates` 23: after `gate_22`, then `--course-stop-past-m` along) → LAND; or a watchdog |
| **LAND** | the reference descends at `--descent-mps` where the estimate is now | touchdown (below the pad height, or `--land-timeout-s`) → SETTLE |
| **SETTLE** | not a motor cut: the throttle ramps down at `--settle-rate` to idle | at idle → WAIT_DISARM |
| **WAIT_DISARM** | throttle minimum until the pilot disarms | the pilot disarms |
| **HANDBACK** | the pilot flipped override off: nothing more is sent this flight. Override back on after a handback → LAND | the pilot disarms |
| **WAIT_CLOSE** | disarmed: the run is closed `--stop-delay-s` later | → DONE |

The other laws branch from HOVER: GATE_HOLD (`--gate-hold-m`), CIRCLE (`--circle-radius`) and
SYSID; `--bench` engages in WAIT_ARM without the pilot with the FC never armed (`NNNN_bench`),
and `--watch S` runs the whole stack S seconds with no pilot and no law (`NNNN_watch`). None of
their profiles is carried by this repository ([Provenance](../history/provenance.md)).

## PREFLIGHT's verdict

Each check is **hard** (it blocks READY) or a warning. The verdict is logged when it flips, and
in full at the arm (`verdict_at_arm` events: PASS, FAIL or WARN per check).

| Check | Hard | What it wants |
|---|---|---|
| MSP link, FC status | yes | the FC answers |
| disarmed | yes | not armed at the verdict |
| ANGLE mode | yes (`--fc-mode angle`) | ANGLE active now, or on the override switch in the aux table |
| PID profile | yes | the FC on `--pid-profile`; the failure message says how to switch it from the sticks |
| rate curves (the ROS 2 graph) | yes | `MSP_RC_TUNING` answered, `rates_type` BETAFLIGHT, no zero rate: the curves every RATE stick goes through |
| receiver map (the ROS 2 graph) | yes | `MSP_RX_MAP` answered and AETR1234, the order the sticks are sent in |
| mode names, override switch off | yes | the mode names read (`MSP_BOXIDS`); override not already on (flipping it on after the arm is the go) |
| override mask and switches | yes (unless `--mask-check skip`) | the run's `override_mask` in the saved dump named for the run (`--fc-dump` / `fc_dump:`; else the drone's only one) `fc_config/<drone>/*/dump_all.txt` (`--mask-check dump`, the default), or the live FC (`cli`) ([The FC link](fc-link.md)) |
| arming blockers | yes (not on `--bench`) | none the FC reports but `ARM_SWITCH` and `MSP` |
| attitude level | yes | the FC's roll and pitch within `--level-tol-deg` |
| battery | yes | at least `--min-cell-v` a cell (3.4 V) on `--cells` (6, pinned; 0 infers the count from the voltage) |
| hover throttle | yes (not on `--fake`) | measured on this drone: `drones.<name>.hover_throttle` in `autonomy.yaml`, a run file's or `--hover-throttle`; not the `defaults:` value or the `--hover-throttle-guess` |
| barometer | no | the FC reports one; without it altitude comes from the ESKF only |
| logging | yes | a record published within the last second and `--min-free-gb` free (2 GB) |
| camera | yes (unless `--camera off`) | at least 80 % of the camera's frame rate over one second |
| IMU at rest, estimator seeded | yes | 2 s of IMU at rest (\|a\| within 0.5 m/s² of g, rotation under 3 deg/s, at least `--min-imu-hz`), then the seed with a gravity residual under 0.5 m/s² |
| native modules | yes (unless `--native off`) | the C++ modules import (their build hashes are printed) |
| cuda dense stage | yes (`--native-cuda require`, the default) | the v2 detector's CUDA stage built for an `sm_` device and initialised; CPU-only is refused on this drone |
| GSC ready (the ROS 2 graph, when GSC is its own process) | yes | `gsc_node` says its engine is loaded and its CUDA graphs are captured (`/vision/gsc_status`), and it is still there, until the arm (after a crash ROS takes about 20 s to notice; the launch prints `gsc_node ENDED` at once). If it ends after the arm, that is one ERROR event and the flight goes on; `ml_gsc_node`, the day-one default, holds GSC itself and has no such line |
| pad camera height | yes (`--camera-pitch pad`) | `pad_camera_height_m` in the drone's `camera_intrinsics.json` ([Calibrate a drone](../runbooks/calibrate-a-drone.md), row 10b) |
| geofence | yes | the course's box (the path to the stop ± `--fence-margin-m` 3 m, `--fence-back-m` behind the start, its top + `--fence-up-margin-m`) contains the pad and clears `--hover-alt` |

## Watchdogs while engaged

From the module docstring: tilt, telemetry stall, link loss, pilot disarm, override off,
battery, flight time (`--max-flight-s` 600), NaN or runaway estimate, geofence, position
uncertainty; the course adds its corridor (`--course-corridor-m` 4) and lost-track handling
(`--course-lost fly_on`, no landing on a lost track since 2026-11-18, a loud rate-limited ERROR instead; `--course-lost-land-s` is opt-in). A **stall guard**
streams a level frame at the last throttle if the control loop stops. Most faults request LAND; a
**KILL** (throttle 0 at once, then WAIT_DISARM) is kept for faults where flying on is worse. The
full table, which fault lands and which kills: [Control](control.md).

SIGINT is the process's explicit stop: throttle 0 at
once, whatever the phase (owner, 2026-09-22; `./run DRONE --stop` sent it until the launcher was removed, 2026-12-08). If the drone is flying and should land instead,
the pilot flips override off.

### The sequencer in C++ (`--native-seq on`)

Stage 6 of [the C++ port](cpp-port-and-ros2.md#stage-6-in-steps) (2026-10-02): `native/sequencer`,
built as `_sequencer_native` (`native/build.sh sequencer`); off, the default, is what flew. The
control tick with its watchdogs and every phase's logic, the phase machine, PREFLIGHT's verdict,
the flight loop and the manual flight are C++ (`SequencerCore`), with the state they own.
`StartSequence` stays as its host (`onboard/seqlib/native_seq.py`): the C++ asks it for the FC
link's records, the estimate, the fusion's state and the laws' commands through one interface,
`Host`, and writes every event's text as the Python wrote it. Held to
`onboard/test_seq_native.py` and to the regression baseline (`tools/replay/run.py check
--native-seq`).

## Session limits

A session that never arms ends itself after `--max-session-s` (1500 s since 2026-09-24). A
flight is capped at `--max-flight-s` (600 s since 2026-09-22).

## The record

Nothing is written while disarmed. The last `--preroll-s` (10 s) of records and video are kept
in memory, and at the arm `~/flightlogs/NNNN_auto/` is opened with that pre-roll, the verdict and
the flight: `flight.aigplog`, `events.txt`, `meta.json`, `camera.mkv`. It closes
`--stop-delay-s` after the disarm. [Logging and reading a run](logging.md).
