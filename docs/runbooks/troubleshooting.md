# Troubleshooting

!!! warning "Stub"
    Seeded with the refusals PREFLIGHT prints and what each means. The field
    traps of the old repository (`FIELD_TRAPS.md`) were not ported; they are to be written
    fresh here as they recur on this code.

## A flight failed or crashed

Read [Deploy and fly, "If a flight fails or crashes, check this first"](deploy-and-fly.md#if-a-flight-fails-or-crashes-check-this-first)
before anything else: the day-one run's map fusion (the view correlation) has never flown, and its fallback is
`runs/planned/ml_gsc_course_tilt00_lap60_asflown_fusion.yaml`.

## The board is not ready for a run

`python3 tools/preflight_day_one.py --drone gollum --run FILE` on the board names what is missing, with the fix
([Day-one preflight](day-one-preflight.md)). The launcher `./run` and its own refusals (the link, the code's age, a file on the board
that is not this checkout's, the dump's mask) were removed on 2026-12-08. What is left of them:

| Symptom | Means | Do |
|---|---|---|
| a `sync-drone.sh` command says the board calls itself `X`, not `gollum` | the wrong drone on that address | use the right alias; every Jetson is `192.168.55.1` on its cable |
| a file on the board is not this checkout's | nothing compares them before a launch now | push before a launch; the run's `bundle.json` records the content and the sha256 of the run file and of each layer under it, and the sha256 of the calibration, the FC dump and the course's map, knots and table |
| something already holds the FC port or the camera | a logger, a service or another launch | stop it (`sudo ~/target/autolog.sh stop` for the boot logger) |
| the named dump says mask N, the run asks `override_mask` 15 | PREFLIGHT ends `not ready: [override mask and switches]` | `msp/fc_override_mask.py` on the board ([Deploy and fly](deploy-and-fly.md), section 2), then commit the dump |

## PREFLIGHT says `not ready`

The failing check names itself; the table of checks and what each wants is on
[The flight sequence](../architecture/flight-sequence.md). Common ones on this stack:
`cuda dense stage` (the C++ built without nvcc; on the laptop type `--native-cuda allow`),
`battery` on a fake (`--cells 4`), `logging` (disk under `--min-free-gb`), `pad camera height`
(no `pad_camera_height_m` in the drone's camera file).

## `./sync-drone.sh DRONE push` ended without an error, but the board is missing files

Read the push's output, not its exit code. The script has no `set -e` and no `pipefail`, and `push()` ends with the laptop's mirror
copy, so `./sync-drone.sh gimli push` exits 0 after a step that failed (seen 2026-12-08: a push to Gimli over USB stopped part way
when the link dropped, and still ended 0). A failed step prints a red line or ssh's own error; a `send_tree` that fails prints
only ssh's or tar's message. After a push over a link that dropped, push again (`--wifi` for the board's other alias) and compare a
file's `sha256sum` on the laptop and on the board.

Two lines every push prints that are not failures:

- `chmod: cannot access 'msp/*.sh'`: `onboard/msp/` has no `.sh` file, so the pattern stays literal. `chmod` still sets the bits
  on the other files; only the "exec bits restored on the board" line is not printed.
- Without `rsync` (Git Bash on Windows has none), `send_tree` falls back to tar and sends whole trees every time: all of `models/`
  (185 MB on 2026-12-08, the probe and timing clips included), whether or not it changed.

## A parameter did not take

`params.py` refuses rather than ignores: an unknown name, a bad type, or an override after a module
read the key. A variable in the shell named like a parameter does nothing: nothing reads the environment. See
[Tune a parameter](tune-a-param.md) for where the value should go and how to prove it flew.

To do: in-flight symptoms (a gate struck on a post, the nose frozen, a lost track, a rocket on
takeoff) and what the run's record shows for each.
