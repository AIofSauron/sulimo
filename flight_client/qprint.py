"""Console-output quieting for the flight client.

Prints are interrupts. Two functions:

- `qprint(*a, **kw)` — no-op when env `QUIET_FLIGHT=1` (or any truthy spelling), else
  prints WITHOUT `flush=True` (buffered — cheap, no per-line OS syscall). Use for all
  non-harness-parsed diagnostic/debug/status output.
- `rprint(*a, **kw)` — ALWAYS prints, buffered (no flush). Use only for the harness-parsed
  witness lines (see the design notes section 2, the protected set) — these must
  never be silenced or gated behind QUIET_FLIGHT, regardless of its value.

Default `QUIET_FLIGHT=0` (unset) so ad-hoc/interactive runs keep their existing visible
console output. Batch/harness runs set `QUIET_FLIGHT=1` to keep the console to just the
witness lines.

Dropping `flush=True` (for both functions) is deliberate and independent of QUIET_FLIGHT:
stdout redirected to a file is already block-buffered by the OS, so the per-line
`flush=True` this codebase used almost everywhere was turning every print into an
immediate syscall for no benefit — the harness only needs the bytes to have landed by the
time it parses the log post-flight, which normal buffering + process-exit flush (and the
explicit `logger.close()` in main.py's `finally:` block) already guarantees.
"""

import params

QUIET_FLIGHT = params.get("QUIET_FLIGHT")

# ---------------------------------------------------------------------------
# FLIGHT_TRACE -- the HOT-LOOP diagnostic stream. DEFAULT OFF.
# ---------------------------------------------------------------------------
# QUIET_FLIGHT above is opt-IN quiet: a bare `python main.py` still paid for
# every recurring in-flight diagnostic. Those are the ones that cost the flight
# -- they fire from the 140 Hz control loop, the ~25 Hz detector worker and the
# per-fix resection path, and (worse than the write itself) they build their
# f-strings, np.round() arrays and dict comprehensions, and one of them took
# ekf_lock, on every firing.
#
# The periodic/per-fix lines are now gated on this flag and DEFAULT OFF, so
# `python main.py` emits only the one-time startup lines and the event/witness
# lines (GATE cleared, COLLISION, RACE FINISHED, MAX_FLIGHT_S, the seed/freeze
# events, the shutdown summaries) -- nothing repeats on a timer. Set
# FLIGHT_TRACE=1 to get the old verbose console back for diagnosis.
#
# Every gated site wraps the STRING CONSTRUCTION too, not just the write: an
# f-string passed to a no-op function is still evaluated, which is most of the
# cost being removed here.
FLIGHT_TRACE = params.get("FLIGHT_TRACE")


def qprint(*a, **kw):
    """No-op under QUIET_FLIGHT=1. Otherwise prints, buffered (flush stripped)."""
    if QUIET_FLIGHT:
        return
    kw.pop("flush", None)
    print(*a, **kw)


def tprint(*a, **kw):
    """Hot-loop diagnostic line: prints only under FLIGHT_TRACE=1.

    Prefer `if FLIGHT_TRACE:` around the whole block at sites where building the
    message costs anything -- calling this with an f-string still pays for the
    f-string. Use tprint() only where the arguments are already cheap."""
    if not FLIGHT_TRACE or QUIET_FLIGHT:
        return
    kw.pop("flush", None)
    print(*a, **kw)


def rprint(*a, **kw):
    """Always prints — for harness-parsed witness lines. Buffered (flush stripped)."""
    kw.pop("flush", None)
    print(*a, **kw)
