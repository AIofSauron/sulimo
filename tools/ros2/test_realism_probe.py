"""realism_probe.py: the crop and the grouped folds."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import realism_probe as rp  # noqa: E402


def test_crop_centres_the_quad_at_1p4_its_extent():
    img = np.zeros((1080, 1920, 3), np.uint8)
    img[500:600, 900:1000] = 255                          # a 100 px white square
    q = [(900, 500), (1000, 500), (1000, 600), (900, 600)]
    c = rp.crop_of(img, q)
    assert c.shape == (64, 64, 3)
    # the window is 140 px: the square spans 64 x 100 / 140 = 45.7 px of the 64, centred
    cols = np.where(c[32, :, 0] > 127)[0]
    assert abs(len(cols) - 45.7) <= 1.5 and abs(cols.mean() - 31.5) <= 1.0, (len(cols), cols.mean())


def test_folds_keep_a_frame_block_together():
    meta = np.array([[f, 0, 10.0] for f in range(0, 3000, 3)] * 2, float)     # real then sim, same frames
    fold = rp.folds_by_block(meta, 5, 150)
    n = len(meta) // 2
    assert np.array_equal(fold[:n], fold[n:])                                    # a pair never splits
    blocks = (meta[:, 0] // 150).astype(int)
    for b in np.unique(blocks):
        assert len(set(fold[blocks == b])) == 1
    counts = np.bincount(fold, minlength=5)
    assert counts.min() == counts.max() == 400, counts                           # 20 blocks, 4 per fold
