# The FC link

!!! abstract "At a Glance (Live ROS 2 Stack)"
    - **Role:** Bidirectional MSP bridge to Betaflight 4.4.3 over 460.8 kbaud UART (or TCP in Lockstep SITL): polls 200+ Hz IMU/battery/status and streams clamped `MSP_SET_RAW_RC` commands with stale-command leveling.
    - **Live ROS 2 node & C++ library:** `fc_link_node` (`ros2_ws/src/aigp_nodes/`) wrapping `native/fc_link/` (`aigp_core`).
    - **Safety boundary:** The code never arms motors; a human pilot always retains hardware RC **ARM/DISARM** (AUX1) and **MSP OVERRIDE** (AUX5) switches.
    - **Key references:** [Architecture Overview](overview.md), [Timing & Latency](timing.md), [Glossary & Notation](../glossary.md). *(The sections below document MSP framing, polling cadence, override verification, and stall-guard behavior.)*
    - **Alternative PC-to-FC bench/indoor link:** For direct PC-to-Betaflight UDP control without a Jetson UART, see [ESP8285 Wi-Fi to Fast SBUS Bridge](../runbooks/esp8285-wifi-sbus-bridge.md).

The Jetson talks to the Betaflight flight controller over one UART, in MSP. Everything the
sequence knows about the FC (IMU, attitude, barometer, status, the sticks it sees, the battery)
comes back through one sequential poller, and everything it asks of the FC goes out as a
continuous `MSP_SET_RAW_RC` stream at `--rc-hz`. The FC only obeys that stream on the channels
its `msp_override_channels_mask` covers, and only while the pilot's override switch is on: the
pilot owns ARM (AUX1) and override (AUX5), and the code never raises ARM. PREFLIGHT checks the
mask and the switches against a saved FC dump, not the live FC, because reading the live FC
means entering the Betaflight CLI, and leaving the CLI reboots the FC.

## Where it lives

| File | Role |
|---|---|
| `onboard/msp/msp.py` | `MSPLink`: MSPv1/v2 framing, one background reader thread, `request()` / `send()` / `request_batch()`, the command IDs |
| `onboard/msp/msp_rc.py` | `RCTransmitter`: the fixed-rate `MSP_SET_RAW_RC` stream and its safety behaviour; channel indices `IDX_*`, `RC_MIN/MID/MAX`, `AUX_LOW/HIGH` |
| `onboard/msp/fc_cli.py` | `BetaflightCli`: the Betaflight CLI over the MSP UART, for settings MSP cannot reach; `wait_for_msp()` |
| `onboard/msp/fc_override_mask.py` | sets the override mask if needed and leaves the dump PREFLIGHT reads; run by hand on the board, and by `./cal` after a recalibration |
| `onboard/msp/fc_backup.py` | the whole FC configuration over the CLI: five text files |
| `onboard/seqlib/consts.py` | `MASK_WANTED`, the AETR/function-order maps, Betaflight mode ids, the MSP names every module shares |
| `onboard/seqlib/link.py` | the override check (`parse_aux`, `check_override_config`, `newest_dump`, `read_dump_config`, `read_override_config`, `angle_with_override`) and the `Poller` |
| `onboard/msp/fc_link_native.py` | `--native-fc on`: `NativeMSPLink` and `NativeRCTransmitter` on the C++ link (`native/fc_link/`, the `_fc_link_native` module); `seqlib.link.NativePoller` is the poller's ([The C++ link](#the-c-link-native-fc-on)) |
| `onboard/fc_config/<drone>/<folder>/` | saved dumps: `version.txt`, `status.txt`, `get_acc_calibration.txt`, `diff_all.txt`, `dump_all.txt` |

`consts.py` and `link.py` are pure moves out of `start_sequence.py` (2026-09-20);
`start_sequence.py` re-exports their names. Tests: `onboard/msp/test_msp_loopback.py` (a fake FC
on a PTY), `test_fc_cli.py` (a fake Betaflight that switches between MSP and CLI and reboots on
`save`/`exit`), `test_fc_override_mask.py` (the 2026-09-18 situation, below). See
[Test inventory](../testing/test-inventory.md).

## How it works

### One port, two directions

```mermaid
flowchart TB
    subgraph Jetson["start_sequence.py threads"]
        direction TB
        subgraph senders[" "]
            direction LR
            P["Poller<br/>thread fc-poll"]
            TX["RCTransmitter<br/>thread msp-rc-tx"]
        end
        L["MSPLink<br/>thread msp-rx"]
        subgraph consumers[" "]
            direction LR
            EST["Estimator<br/>on_imu / on_attitude"]
            LOG["FlightLog<br/>fc_* topics"]
        end
    end
    FC["Betaflight FC<br/>one MSP reply per serial tick"]
    P -- "request(): RAW_IMU, ATTITUDE,<br/>ALTITUDE, STATUS, RC, ANALOG" --> L
    TX -- "send(): SET_RAW_RC at rc_hz<br/>no reply awaited" --> L
    L <== "UART, 460800 baud" ==> FC
    P --> EST
    P --> LOG
```

`MSPLink` (`msp.py`) opens the port `exclusive=True`, so nothing else can hold it, and drains it
from one reader thread that routes each reply to whoever is waiting for that command.
`request()` blocks the caller until the reply arrives (a `!` reply raises `MSPError`, silence
`MSPTimeout`); `send()` is fire-and-forget and is what the RC stream uses. The port is
`DEFAULT_PORT` in `consts.py`: `/dev/betaflight` if it exists, else `/dev/ttyTHS1`, at
`--baud` 460800.

### The serial-tick budget

Betaflight answers one MSP command per serial-task tick per port, and every RC frame the
transmitter sends costs a tick too. The tick rate is the FC setting `serial_update_rate_hz`:
2000 on Gollum since 2026-09-19, 100 before (the `Poller` docstring and `autonomy.yaml`'s
`rc_hz` comment). At 460800 baud one request/reply round trip is about 1 ms, so the sequential
poller can make about 900 requests/s; at the old 100 Hz it was about 100/s (`--poll-hz` help).

### The poller

`seqlib.link.Poller` sends one request at a time on its own thread, each stream at its own rate,
most overdue first. Six streams exist:

| Stream | MSP command | Default in `Poller.DEFAULT_HZ` | Topic |
|---|---|---|---|
| `imu` | `MSP_RAW_IMU` (102) | 200 | `fc_imu` (and `Estimator.on_imu`) |
| `attitude` | `MSP_ATTITUDE` (108) | 50 | `fc_attitude` (and `Estimator.on_attitude`) |
| `altitude` | `MSP_ALTITUDE` (109) | 10 | `fc_altitude` |
| `status` | `MSP_STATUS` (101) | 5 | `fc_status` |
| `rc` | `MSP_RC` (105) | 10 | `fc_rc` |
| `battery` | `MSP_ANALOG` (110) | 2 | `fc_battery` |

`--poll-hz name=hz,...` overrides single streams on top of `DEFAULT_HZ`; 0 turns a stream off,
except `imu=0`, which gives the IMU every request nothing else is due for (the old behaviour).
A reply timeout (50 ms) counts in `timeouts` and moves on; an `MSPError` or `OSError` stops the
poller and sets `error`, which the sequence treats as link loss. A decode error is logged as a
`warn` event and never stops it. Counters `ticks`, `timeouts` and `imu_n` land in `meta.json`
under `poller`. At session start the console prints one `FC polls: ...; RC stream N Hz` line.

### The RC stream

`msp_rc.RCTransmitter` streams `MSP_SET_RAW_RC` at a fixed rate from a background thread,
because Betaflight treats MSP RC like a radio link and fails safe when the stream stops. In
order of precedence (its docstring):

1. an unhandled exception in the send loop stops the stream, and the FC fails safe;
2. no `set_control()` within `command_timeout_s`: sticks neutral, throttle minimum, AUX1 low;
   the stream keeps running;
3. `max_throttle` clamps throttle whatever the caller asks;
4. `close()` disarms, sends idle frames, then stops.

The sequence starts the stream once, at session start, and streams the whole session
(`start_sequence.start_stream`, `command_timeout_s = --cmd-timeout-s`, 2.0 s; the stall guard
acts first). The reason is a bench finding of 2026-09-16 (run 0018): with override on and no
MSP frame since boot the FC went `RX_FAILSAFE`, and with frames it froze on the last one, so
"send nothing until ready" left the pilot with no throttle.

### Channel order

`MSP_SET_RAW_RC` is in receiver channel order, Betaflight's `map AETR1234`: 0 roll, 1 pitch,
2 throttle, 3 yaw, 4 AUX1, 5 AUX2, ... (`IDX_*` in `msp_rc.py`). `MSP_RC` reads back `rcData` in
Betaflight's function order: roll, pitch, yaw, throttle, aux (`FN_*` and `FN_TO_RAW` in
`consts.py`). The `fc_rc` topic's fields are `fn0`, `fn1`, ... in that function order.

### The override mask

`msp_override_channels_mask` counts receiver channels: bit 0 roll, 1 pitch, 2 throttle, 3 yaw,
4 and up the AUX channels (AUXn is bit 3+n). Measured on Bilbo 2026-09-16 (runs 0020, 0022):
with mask 8 and override on, the FC kept the pilot's throttle, because 8 is yaw.

- `MASK_THROTTLE` = 4: throttle only, the pilot flies roll, pitch and yaw. The default from
  2026-09-16 for the first hovers.
- `MASK_WANTED` = 15: all four sticks. What Gollum 0185 flew (2026-09-22), the default since
  2026-09-24 (`consts.py`, `autonomy.yaml` `override_mask: 15`, `--override-mask`).

`check_override_config(mask, aux_ranges, wanted)` passes only when the aux table has an ARM
range and an MSP OVERRIDE range (Betaflight mode ids 0 and 50), the mask covers neither of their
channels ("the Jetson could hold the pilot's switch"), the mask covers throttle (the altitude
loop's only actuator), and the mask equals `--override-mask`. Its detail line names the sticks
and switches, e.g. `mask 15 (0b1111: roll+pitch+throttle+yaw); ARM AUX1 1600-2100, OVERRIDE
AUX5 1700-2100`. PREFLIGHT separately requires ANGLE either active or on the override switch
(`angle_with_override`), and the override switch off before the arm.

### PREFLIGHT's mask check: dump, cli or skip

```mermaid
flowchart TB
    A["#8209;#8209;mask-check"] -->|"dump, the default"| B["#8209;#8209;fc-dump (a run yaml's fc_dump:),<br/>or the drone's only fc_config/&lt;drone&gt;/*/dump_all.txt;<br/>several and none named: refused"]
    A -->|"cli"| C["read_override_config:<br/>enter the CLI, get the mask, print aux,<br/>leave (the FC reboots), wait_for_msp"]
    A -->|"skip"| D["reported as a WARN,<br/>not checked"]
    B --> E["read_dump_config:<br/>msp_override_channels_mask, aux lines"]
    C --> F["check_override_config(mask,<br/>parse_aux(aux), #8209;#8209;override-mask)"]
    E --> F
    F --> G["PREFLIGHT: override mask and switches"]
```

`--mask-check dump` (the default, `autonomy.yaml` `mask_check: dump`) never asks the FC. It reads
the `onboard/fc_config/<drone>/*/dump_all.txt` **named** for the run (`--fc-dump`, which a run yaml or its
profile sets as `fc_dump:`; else the drone's only dump; two or more with none named is
refused, listing them -- never "the newest by folder name") beside `start_sequence.py` (`~/target/fc_config/` on the board); the
resolved path and its sha256 go to the events, `meta.json` and the bundle's `launch_settings`, and the console says
`override mask and aux table from the saved dump <path>`. A missing dump is a FAIL naming
`msp/fc_override_mask.py N`. The FC and that file therefore have to agree, and the file has to be
re-made after every FC configuration change.

`--mask-check cli` reads the live FC, but leaving the CLI reboots the FC, and on Bilbo a CLI
reboot left the FC silent on the UART until a power cycle (2026-09-16). It is never the boot
default (`start_sequence.py` docstring, `autonomy.yaml` comment).

### The CLI, and why its reboot matters

Betaflight 4.4 has no MSP message for some settings (the accelerometer zero,
`acc_calibration`, is the one `fc_cli.py` was written for). The FC enters CLI mode when it sees
`#` on an MSP port while disarmed and answers with a `# ` prompt; it leaves only by rebooting:
`save` writes the EEPROM first, `exit` discards. Either way the MSP link is gone for a few
seconds; `wait_for_msp()` polls `MSP_FC_VARIANT` until it answers (15 s limit).
`BetaflightCli` is a context manager whose exit always reboots (`save` if called, else `exit`).
Nothing else may hold the port meanwhile, and `write_settings` refuses if the FC reports armed.

### `fc_override_mask.py`

`fc_override_mask.py MASK` does in one command what was being done by hand. The reason is
2026-09-18: a folder made for the mask-15 dump but left empty kept the check on the previous
day's mask-4 dump, and every run of the morning ended `not ready: ['override mask and switches']`
with the FC already on 15. It:

1. refuses if another process holds the port (`pgrep` for `start_sequence`, `sysid_logger`,
   and the other port users) or the FC reports armed;
2. reads the live mask over the CLI; if it differs, `set` + `save` (the FC reboots);
3. dumps the FC (`fc_backup.backup`) into `fc_config/<drone>/<date>_<n>_mask<MASK>[_<why>]/`,
   `n` the next free index that day, runs the sequence's own check on it, and checks it is the
   file `newest_dump` will pick.

One reboot when the mask was already right, two when it had to be set. The board has no RTC, so
a folder dated by its stale clock can sort before an existing one; the script refuses that
before touching the FC and asks for `--date`. Exit 0 only when the check passes on the file the
sequence will read.

It is run on the board, props off: by hand (`python3 ~/target/msp/fc_override_mask.py MASK --date YYYY-MM-DD --why NOTE`, then
the new folder copied into `onboard/fc_config/DRONE/` on the laptop and committed), or by `./cal DRONE` after a recalibration, which
also copies it. The launcher `./run`, whose `--mask` did both and whose check stopped a run on a dump with another mask, was
removed on 2026-12-08. See [Deploy and fly](../runbooks/deploy-and-fly.md).

### `fc_backup.py`

Writes `version.txt`, `status.txt`, `get_acc_calibration.txt`, `diff_all.txt` (paste into the
Betaflight CLI to restore; it ends with `save`) and `dump_all.txt` (every setting). Default
output is a numbered run directory `~/flightlogs/NNNN_fc_backup/` (see [Logging](logging.md));
`--out DIR` overrides. A `dump_all.txt` under 500 lines or a `diff_all.txt` under 5 is refused
as truncated. The FC reboots on leaving the CLI (about 3 s).

## The C++ link (`--native-fc on`)

Stage 1 of [the C++ port](cpp-port-and-ros2.md) (2026-09-26): the whole link in C++ under
`native/fc_link/`, built as `_fc_link_native` by `native/build.sh fc_link`, switched
by `start_sequence.py --native-fc on`. Off, the default, is the Python that flew 0185.

| C++ (`native/fc_link/`) | Ports | Python face |
|---|---|---|
| `fc_link_core.hpp`: codec, `Decoder` | `msp.crc8_dvb_s2`, `encode_v1/v2`, `_Decoder` (junk or a bad checksum costs one byte, and the decoding goes on behind it) | `_fc_link_native` |
| `fc_link_core.hpp`: `decode_*` | `Poller._handle`'s formats, `_parse_status`, `_parse_analog`, `MSPLink.status`; a short reply raises the same `struct.error` with CPython's message | `NativePoller._handle` |
| `fc_link_core.hpp`: `PollSched` | `Poller._pick` and the per-stream rates | `NativePoller._pick` |
| `fc_link_core.hpp`: `TxCore` | `RCTransmitter`'s frame: `set_control` (Python's round half to even, a NaN raising its `ValueError`), `arm`, `disarm`, the stale-command neutralise, the throttle clamp; **and the stall guard** | `NativeRCTransmitter` |
| `serial_link.hpp`: `SerialLink` | `MSPLink`'s port (exclusive `flock`, termios raw), reader thread, `request`/`send` | `NativeMSPLink` (a `MSPLink` subclass: its decoding helpers over the C++ request) |
| `serial_link.hpp`: `PollThread`, `TxThread` | `Poller._loop`; `RCTransmitter._loop` with the guard's check | used on a `NativeMSPLink`; on a Python link (the fake FC) the Python loops drive the same C++ core |

The core reads no clock: every call that needs the time is handed it, so the same code runs on
the board's clock (the threads read `CLOCK_MONOTONIC`, `time.monotonic()`'s clock) and on the
replay's virtual clock.

**The stall guard has one writer now.** On the Python path it is `StartSequence.stall_guard`, a
second thread calling `set_control` every 50 ms. With `--native-fc on` it is the transmitter's
own check (`guard_start`, `guard_state`, `beat`): the sequence tells it the phase on every
`set_phase` (airborne; and open, i.e. not `DONE`, `WAIT_CLOSE` or `HANDBACK`, which ends it for
good as the thread returned) and the control loop's tick time on every tick, and the check runs
on the stream's thread. The rule and the timing are unchanged: every 50 ms from the guard's
start, while airborne and the last tick is older than `--stall-s`, a level frame at
`max(idle_throttle, hover_throttle - 0.05)`, and a `warn` event once. (In RATE the ROS 2 graph's
guard levels on the FC's attitude after `--rate-stall-s`: [what stops, who notices](ros2.md).)

Three things an audit of the port found on 2026-09-26, fixed the same day:

- **The stream never calls Python.** The first port called the warning from the stream's
  thread; blocked on the log's lock (the stalled main loop may hold it), it stopped every frame,
  1.5 s of silence in the audit's test where the flown code kept streaming. Now the core only
  counts stalls (`guard_stalls`) and a small `stall-notify` thread reports them.
  `test_msp_loopback.py --native` holds it: 100 frames/s of the level frame at the last throttle while
  the warning is stuck.
- **The guard after a handback.** On override-back-on after a handback, `start_sequence`
  started the guard while the phase was still HANDBACK; the flown thread tested its `while`
  at once and exited, so that landing flew unguarded. The guard now starts after the switch to
  LAND (on both paths); a guard started in a closed phase ends at once, in the C++ and in the
  replay's harness, as the thread did.
- **Bounded stops, and no C++ thread calls Python.** The poll loop queues its replies and a
  daemon Python thread (`fc-poll`) decodes and publishes them, so the interpreter's shutdown
  treats it as it treated the flown poller (a second audit, 2026-09-27, had a C++ thread still
  calling Python at exit abort the process). The C++ threads stop within 1 s or are left to
  finish on their own, as the Python's `join(timeout=1.0)` did, and refuse a restart after that.

What it is held to:

- `onboard/msp/test_fc_link_native.py`: the C++ against the flown Python on random and edge
  inputs (codec; decoder streams cut at random; every decoder, values, types and errors; the
  scheduler, bit for bit; the transmitter through the real `RCTransmitter._loop`; the guard).
- `onboard/msp/test_msp_loopback.py --native`: the driver, the stream thread, the poll thread
  and the guard on the PTY fake FC.
- `tools/replay/run.py check --native-fc`: the 0185 replay and the fourteen fake flights with
  the C++ link, against the baseline the flown Python made: identical, file for file
  ([The replay driver](../testing/replay.md)).
- `onboard/test_start_sequence.py --native-fc`: the fake-flight suite with the switch on.

!!! note "Not proven here"
    The serial driver and its threads ran against a PTY, never a Betaflight board; the replay
    runs the core on the virtual clock with the stream and the guard as tasks. Latency and
    jitter of the C++ threads on the Orin are unmeasured.

## Options and parameters that shape it

| Option (`autonomy.yaml` key) | Default | Effect |
|---|---|---|
| `--port` | `/dev/betaflight`, else `/dev/ttyTHS1` | the MSP UART |
| `--baud` | 460800 | must match the FC's MSP port baud |
| `--rc-hz` (`rc_hz`) | 100 | RC frames per second; each costs an FC serial tick |
| `--poll-hz` | `imu=200,attitude=50,altitude=2,rc=5,battery=1` | per-stream poll rates over `Poller.DEFAULT_HZ`; status stays at 5 |
| `--cmd-timeout-s` | 2.0 | `RCTransmitter`'s own stale timeout |
| `--max-throttle` (`max_throttle`) | 0.55 in `autonomy.yaml` (0.60 in `args.py`) | the transmitter's hard throttle clamp |
| `--override-mask` (`override_mask`) | 15 (`MASK_WANTED`) | the mask PREFLIGHT expects |
| `--mask-check` (`mask_check`) | `dump` | `dump`, `cli` (reboots the FC) or `skip` |
| `--fc-dump` (`fc_dump`) | none: the drone's only dump | the `dump_all.txt` (or its folder) for `--mask-check dump`; several dumps and none named is an error |
| `--no-override-check` | off | skips the mode-name, override-switch and mask checks (implied by `--bench`) |

The `--poll-hz` default is what Gollum 0185 flew (2026-09-22), the default since 2026-09-24
(`seqlib/args.py`); `runs/course.yaml` also sets it, with `rc_hz: 100` and `override_mask: 15`.
`autonomy.yaml` sets `rc_hz`, `override_mask` and `mask_check` but not `poll_hz`. How the layers combine: [Configuration layers](../configuration/layers.md);
every option: [autonomy reference](../configuration/autonomy-reference.md).

FC-side settings the stack relies on (`calibration/README.md`, step 2): `msp_override_channels_mask`,
`map AETR1234`, `rc_expo = 0`, MSP OVERRIDE on an aux switch, no ANGLE range for `course` (RATE); re-dump after any
change. Each setting and what checks it: [Calibrate a drone](../runbooks/calibrate-a-drone.md), step 2.

## What flew on 0185

From [Provenance](../history/provenance.md) and the dump itself:

- Dump `onboard/fc_config/gollum/2026-09-22_1_acclpf10/`, the one PREFLIGHT read. Betaflight
  4.4.3 (`BF_BLOCK2 (SH74)`, board `NONEH743`, MSP API 1.45).
- `msp_override_channels_mask = 15`, `acc_lpf_hz = 10`, `serial_update_rate_hz = 2000`, MSP on
  serial ports 1 and 3 at 460800, `map AETR1234`.
- Aux table: ARM on AUX1 (1600-2100), MSP OVERRIDE (mode 50) on AUX5 (1700-2100), ANGLE on AUX5
  over 900-2100, so ANGLE is on whatever the switch.
- `failsafe_procedure = AUTO-LAND`, `failsafe_throttle = 1200`, `failsafe_off_delay = 50`
  (`diff_all.txt`).
- Polls imu 200 Hz, attitude 50, altitude 2, status 5, rc 5, battery 1; RC stream 100 Hz.

The acc_lpf change is commit `562edd3` in the old repository ("the FC at `acc_lpf_hz` 10 with
its dump"). This repository keeps only that one Gollum dump (Provenance, "Other drones"). Settled (2026-12-06): 10 is deliberate,
what 0185 flew; 0122-0135 flew 100 before it ([The simulator](simulator.md)). `calibration/README.md` said 100 until 2026-12-06.

!!! note "Open engineering notes"
    - The staleness question: whether Betaflight lapses a silent MSP override back to the radio
      is still to be verified on the bench (`start_sequence.py` docstring, TODO 3).
    - Measured poll rates achieved on 0185-class runs (the `poller` block of a `meta.json`), and
      the rate at which `timeouts` grows; no pulled run of 0185 exists.
    - The `fc_status` arming-disable decoding and which blockers PREFLIGHT tolerates.
    - The stall guard and its level frame at the last throttle; link-loss handling in the watchdogs
      (belongs partly in [Flight sequence](flight-sequence.md)).
    - The meaning of aux modes 40, 41 and 43 in Gollum's table.
    - `--override-mask`'s help text in `seqlib/args.py` still says "8 = throttle only"; throttle
      is bit 2 (mask 4), 8 is yaw (`consts.py`, `autonomy.yaml`). The `--poll-hz` help's
      "Default imu 200, attitude 50, altitude 10, status 5, rc 10, battery 2" is
      `Poller.DEFAULT_HZ`, not the option's default.
