"""tools/sysid/fit_gollum_plant.py: Gollum's plant fitted from its PQ1 flights (tools/ros2/plant/gollum.yaml `fit`).

    python3 -s -m pytest tools/sysid/test_fit_gollum_plant.py -q

The fit's pieces on synthetic data with known answers; the fit on Gollum's own PQ1 flights where this
machine has them (skipped otherwise).
"""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(REPO, "tools", "ros2"), os.path.join(REPO, "flight_client"),
           os.path.join(REPO, "onboard")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fit_gollum_plant as F   # noqa: E402


def test_first_order_delay_recovers_a_known_loop():
    """A target stepping about at random, through 80 ms of dead time, a 170 ms lag and a 0.97 gain with a 0.3 deg
    trim: the grid fit returns those numbers (the grid's own 10 ms)."""
    rng = np.random.default_rng(3)
    dt = 0.01
    t = np.arange(0.0, 60.0, dt)
    u = np.repeat(rng.normal(0.0, 4.0, len(t) // 50 + 1), 50)[:len(t)]
    ud = np.concatenate([np.full(8, u[0]), u[:-8]])
    al = dt / (0.17 + dt)
    y = np.empty(len(t))
    y[0] = u[0]
    for k in range(1, len(t)):
        y[k] = y[k - 1] + al * (ud[k] - y[k - 1])
    y = 0.97 * y + 0.3
    rms, d, tau, gain, trim = F.first_order_delay(t, u, y)
    assert abs(d - 0.08) < 1e-9 and abs(tau - 0.17) < 1e-9, (d, tau)
    assert abs(gain - 0.97) < 2e-3 and abs(trim - 0.3) < 0.02 and rms < 0.02, (gain, trim, rms)


GOLLUM_LOGS = tuple(r for r in F.ROOTS if os.path.isdir(r))


@pytest.mark.skipif(not GOLLUM_LOGS, reason="Gollum's PQ1 logs are not on this machine")
def test_the_fit_on_gollums_flights():
    """Run 0185, the 17-crossing course run: the attitude loop's dead time 50-100 ms and lag 100-220 ms with a gain
    of 0.85-1.0 (Frodo's box steps: 80 ms, 150-180 ms, 0.94-0.98), the hover throttle at 23.2 V 0.214 (flown 0.215),
    the linear drag 0.256 /s at a speed p95 under 2 m/s."""
    run = next((os.path.join(r, "0185_auto") for r in GOLLUM_LOGS if os.path.isdir(os.path.join(r, "0185_auto", "csv"))), None)
    if run is None:
        pytest.skip("0185 not here")
    x = F.fit_run(run)
    p = x["attitude"]["pitch"][0]
    assert 0.05 <= p["delay_s"] <= 0.10 and 0.10 <= p["tau_s"] <= 0.22 and 0.85 <= p["gain"] <= 1.0, p
    assert abs(x["thrust"]["stack_form_n2"]["u_hover_at_v_ref"] - 0.214) < 0.003, x["thrust"]
    d = x["drag_body"]
    assert abs(d["linear"]["c"] - 0.256) < 0.01 and d["speed_p95"] < 2.0, d
