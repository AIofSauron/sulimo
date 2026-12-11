# Fake flight

!!! warning "Stub"
    The command and the substitutions are here; the scenarios, the fake FC's and pilot's
    options and how to read a fake run are owed.

A fake flight runs `start_sequence.py` on the laptop against a fake FC, a scripted pilot and a
toy plant (`onboard/seqlib/fakes.py`). The board's defaults apply, so the command says what the
laptop lacks:

| Substitution | Why |
|---|---|
| `--native off --native-cuda allow` | no C++ modules on the laptop; `--native-cuda require` (the default) is refused with `--native off` |
| `--camera off --gate-source fake` | no camera; a fake gate source seen from the estimate |
| `--cells 4` | the fake FC reports a 4S pack (16.4 V); the default `--cells 6` fails it |
| `--hover-throttle 0.38 --hover-v-ref 16.0` | the toy plant hovers at 0.38 |
| `--min-free-gb 0.5` | when the laptop's drive has under 2 GB free (the `logging` check) |
| `--runs-dir fake_runs --config ""` | runs go to `fake_runs/` (ignored by git); no `autonomy.yaml` |

The command, with a fast sequence: [First run](../getting-started/first-run.md). The fake has no
horizontal physics: it proves the mechanics, not the hold. The test harness's scenarios
(`onboard/test_start_sequence.py`, `--fake-pilot` names) are the catalogue of what a fake can
exercise: [Test inventory](../testing/test-inventory.md).

To do: the `--fake-pilot` scenarios one by one; the course on the fake map; reading
`fake_runs/NNNN_auto/` with `pad_run_report.py`; cleaning up (`fake_runs/` and the temporary
flight folders the test pool leaves, ~100 MB each).
