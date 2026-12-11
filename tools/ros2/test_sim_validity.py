"""sim_validity.py: Kendall's tau-b against scipy's definition, worked by hand."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_validity as sv  # noqa: E402


def test_tau_b_extremes_and_a_known_value():
    assert sv.kendall_tau_b([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert sv.kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    # one swapped pair of 10: (9 - 1) / 10 = 0.8
    assert abs(sv.kendall_tau_b([1, 2, 3, 4, 5], [1, 2, 3, 5, 4]) - 0.8) < 1e-12
    # a tie in x: concordant 5, discordant 0, x-ties 1 -> 5 / sqrt(5 x 6) = 0.9129
    assert abs(sv.kendall_tau_b([1, 1, 2, 3], [1, 2, 3, 4]) - 5 / (30 ** 0.5)) < 1e-12


def test_tau_boot_ci_and_sign_agreement():
    import numpy as np
    x = np.arange(30.0)
    lo, hi = sv.tau_boot(x, x, 500)
    assert lo == hi == 1.0, (lo, hi)                     # a perfect ranking stays perfect on every draw
    rng = np.random.default_rng(1)
    lo, hi = sv.tau_boot(x, rng.permutation(x), 500)
    assert lo < 0 < hi, (lo, hi)                         # an unrelated ranking: the CI straddles 0
    real = {"a": (0.01, [0.005, 0.02]), "b": (-0.02, [-0.03, -0.01]), "c": (0.0, [-0.01, 0.01]), "d": (0.03, [0.01, 0.05])}
    sim = {"a": {"dJr": 0.002, "dJr_ci": [0.001, 0.003]}, "b": {"dJr": 0.001, "dJr_ci": [-0.001, 0.003]},
           "c": {"dJr": -0.5, "dJr_ci": [-0.6, -0.4]}, "d": {"dJr": 0.004, "dJr_ci": [-0.001, 0.009]}}
    # sure (real CI excludes 0): a, b, d; same sign: a, d; of those the sim also sure: a only
    assert sv.sign_agreement(real, sim) == (2, 3, 1, 1)
