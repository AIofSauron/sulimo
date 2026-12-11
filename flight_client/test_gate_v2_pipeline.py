"""DET_V2_PIPELINE: the C++ frame pipeline gives the synchronous path's output, one frame late.

What is checked, and only this:

  1. ORDER. Frames come back in submission order, each with the capture time it was
     submitted with (the ESKF rewinds to that epoch, so a swapped t_cap is a silent
     mis-timed fix, not a visible failure).
  2. EXACTNESS. Per frame, the corners and the verdicts are what
     `detect_gates_v2` + `judge_all` produce on the same frame synchronously -- the same
     floats, the same reasons, not "close".
  3. THE CACHE. The polled frame's result is installed for the ordinary Python path, so
     `detect_gates_v2(img)` on the image the poll handed back returns THE SAME objects
     (no recompute) and `judge_all(gcs, img)` the same verdicts. This is what lets
     gate_hold.measure -> detect_and_observe_v2 run unchanged on a pipelined frame.
  4. The synchronous path still works after `pipeline_stop()` (the segmenter's pool is
     handed back; see pipeline_async_v2.cpp).

Skipped unless DET_V2_NATIVE=1 and the module is built for this Python.
"""
import os

import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:       # was os.environ.setdefault: AIGP_DRONE is a parameter now
    params.override({"AIGP_DRONE": "gollum"}, "test: test_gate_v2_pipeline")   # gollum: the one calibration in this repository

import numpy as np                                    # noqa: E402
import pytest                                         # noqa: E402

pytest.importorskip("gate_corners_v2")
pytest.importorskip("cv2")

import params  # noqa: E402
if not params.get("DET_V2_NATIVE", live=True):
    pytest.skip("DET_V2_NATIVE=1 only (the pipeline is the native path)", allow_module_level=True)

import cv2                                            # noqa: E402

import gate_v2_native as v2n                          # noqa: E402

try:
    v2n._native_module()
except ImportError as e:                              # not built for this interpreter
    pytest.skip(str(e), allow_module_level=True)

from test_gate_corners_v2 import pose, render         # noqa: E402

W_SMALL = 480                                         # the detector's work, at a test's cost


@pytest.fixture(scope="module")
def frames():
    """Five distinct frame OBJECTS (three gate poses, two of them repeated): the cache is
    keyed on identity, so a repeat must not be able to pass by accident."""
    small = []
    for z in (6.0, 8.0, 11.0):
        R, t = pose(Z=z)
        img = render(R, t)
        h = int(round(img.shape[0] * W_SMALL / float(img.shape[1])))
        small.append(np.ascontiguousarray(cv2.resize(img, (W_SMALL, h),
                                                     interpolation=cv2.INTER_AREA)))
    return [small[0], small[1], small[2], small[0].copy(), small[1].copy()]


def _key(gcs, verdicts):
    """Everything the two stages produced for a frame, as comparable plain data."""
    out = []
    for g in gcs:
        p = g.pose
        out.append((np.asarray(g.uv8, np.float32).tobytes(),
                    np.asarray(g.vis8).tobytes(), tuple(g.src8), bool(g.pose_trusted),
                    tuple(g.demoted), tuple(g.reasons),
                    None if p is None else (np.asarray(p.rvec, np.float64).tobytes(),
                                            np.asarray(p.tvec, np.float64).tobytes(),
                                            float(p.range_m), float(p.reproj_max_px),
                                            int(p.n_pts)),
                    tuple(int(v) for v in g.cand.bbox), float(g.cand.area_px),
                    tuple(g.cand.trace)))
    for v in verdicts:
        out.append((v.label, float(v.score), tuple(v.reasons)))
    return out


def test_pipeline_is_the_synchronous_path_one_frame_late(frames):
    K, dist = None, None                              # camera_model's, as the flight path uses
    sync = []
    for img in frames:
        gcs = v2n.detect_gates_v2(img, K, dist)
        sync.append(_key(gcs, v2n.judge_all(gcs, img, K)))

    polled = []
    for i, img in enumerate(frames):
        seq = v2n.pipeline_submit(img, 100.0 + i, K=K, dist=dist)
        assert seq == i                               # submission order, from 0
        if i:
            polled.append(v2n.pipeline_poll(wait=True))
    polled.append(v2n.pipeline_poll(wait=True))
    assert len(polled) == len(frames)

    for i, res in enumerate(polled):
        assert res is not None
        t_cap, img_p, gcs, verdicts = res
        assert t_cap == 100.0 + i                     # its OWN frame's capture time
        assert img_p.shape == frames[i].shape
        assert np.array_equal(img_p, frames[i])       # the pipeline's own copy of that frame
        assert _key(gcs, verdicts) == sync[i], "frame %d differs from the synchronous path" % i

    # The last polled frame is the one still in the cache: the ordinary path must find it.
    t_cap, img_p, gcs, verdicts = polled[-1]
    assert gcs, "the rendered gate must segment, or the identity checks below are vacuous"
    assert v2n.detect_gates_v2(img_p, K, dist) is gcs
    assert v2n.judge_all(gcs, img_p, K) is verdicts
    assert v2n.last_strong_mask(img_p) is not None
    assert v2n.detect_gates_v2(frames[0], K, dist) is not gcs   # anything else recomputes

    assert v2n.pipeline_pending() == 0
    assert v2n.pipeline_throughput_hz() > 0.0
    v2n.pipeline_stop()

    # The synchronous path after the pipeline: same answers, on the pool it was handed back.
    gcs0 = v2n.detect_gates_v2(frames[0], K, dist)
    assert _key(gcs0, v2n.judge_all(gcs0, frames[0], K)) == sync[0]
