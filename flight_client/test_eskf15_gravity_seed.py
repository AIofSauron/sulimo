"""The ESKF takes its gravity magnitude from the at-rest seed (METHOD 4.2).

    python3 -m pytest flight_client/test_eskf15_gravity_seed.py -q
"""
import importlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _fresh(env=None):
    """eskf15 re-imported under `env` ({ESKF15_G_*: value}; every other parameter at its
    file default). params._reset_for_tests forgets the previous import's reads."""
    import params
    params._reset_for_tests()
    params.override(env or {}, "test_eskf15_gravity_seed")
    import eskf15
    return importlib.reload(eskf15)


def _rest_run(e, a_rest, seconds=10.0, hz=92.0):
    dt = 1.0 / hz
    for k in range(int(seconds * hz)):
        e.predict(a_rest, np.zeros(3), dt, t_us=int((k + 1) * dt * 1e6))
    return e


def test_seed_sets_gravity_magnitude():
    eskf15 = _fresh()
    e = eskf15.ESKF15(spawn_yaw=0.0)
    a_rest = np.array([0.0, 0.0, -9.79])          # sensor reads 0.2 % low, level
    e.seed_from_rest(a_rest, w_samples=np.zeros((10, 3)), yaw=0.0)
    assert abs(e.g_seed - 9.79) < 1e-9
    assert np.allclose(e.g_ned, [0.0, 0.0, 9.79])
    assert e.at_rest_residual(a_rest) < 1e-6


def test_no_vertical_drift_at_rest_with_seeded_gravity():
    eskf15 = _fresh()
    e = eskf15.ESKF15(spawn_yaw=0.0)
    a_rest = np.array([0.0, 0.0, -9.79])
    e.seed_from_rest(a_rest, w_samples=np.zeros((10, 3)), yaw=0.0)
    _rest_run(e, a_rest, seconds=10.0)
    assert np.linalg.norm(e.p) < 0.01, e.p        # was 0.5 * 0.02 * 100 = 1 m with a fixed 9.81


def test_fixed_gravity_when_disabled():
    eskf15 = _fresh({"ESKF15_G_FROM_SEED": "0"})
    e = eskf15.ESKF15(spawn_yaw=0.0)
    a_rest = np.array([0.0, 0.0, -9.79])
    e.seed_from_rest(a_rest, w_samples=np.zeros((10, 3)), yaw=0.0)
    assert e.g_seed is None and np.allclose(e.g_ned, [0.0, 0.0, 9.81])
    _rest_run(e, a_rest, seconds=10.0)
    assert 0.9 < abs(e.p[2]) < 1.1, e.p           # the free-fall drift the seed removes


def test_seed_out_of_tolerance_keeps_the_constant():
    eskf15 = _fresh()
    e = eskf15.ESKF15(spawn_yaw=0.0)
    e.seed_from_rest(np.array([0.0, 0.0, -8.0]), yaw=0.0)   # moving, or wrong units
    assert e.g_seed is None and np.allclose(e.g_ned, [0.0, 0.0, 9.81])


def test_tilted_seed_uses_the_norm():
    eskf15 = _fresh()
    e = eskf15.ESKF15(spawn_yaw=0.0)
    a_rest = np.array([0.3, -0.2, -9.775])
    e.seed_from_rest(a_rest, w_samples=np.zeros((5, 3)), yaw=0.0)
    assert abs(e.g_seed - np.linalg.norm(a_rest)) < 1e-9
    assert e.at_rest_residual(a_rest) < 1e-6
    _rest_run(e, a_rest, seconds=5.0)
    assert np.linalg.norm(e.p) < 0.01, e.p


def test_exact_981_seed_is_byte_identical_to_before():
    eskf15 = _fresh()
    e = eskf15.ESKF15(spawn_yaw=0.0)
    e.seed_from_rest(np.array([0.0, 0.0, -9.81]), yaw=0.0)
    assert np.array_equal(e.g_ned, eskf15.G_NED)
