"""real_plate.py: the gates' silhouette against the labels' corners, and the near-plane clip."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gt_corners  # noqa: E402
import real_plate as rp  # noqa: E402
import sim_camera as sc  # noqa: E402


def test_clip_near_cuts_a_triangle_at_the_plane():
    tri = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, -1.0], [0.0, 1.0, 1.0]])
    poly = rp._clip_near(tri, 0.05)
    assert len(poly) == 4 and (poly[:, 2] >= 0.05 - 1e-12).all(), poly
    # the cut on the edge (0,0,1)-(1,0,-1) lands at x = 0.475
    assert np.isclose(sorted(poly[:, 0])[-1], 0.475), poly


def test_silhouette_matches_the_labelled_outer_square():
    import cv2
    cam = sc.Camera.for_drone("gollum")
    gates = gt_corners.load_gates()
    g = gates[0]
    # 8 m in front of gate 1 on its axis, level, looking along the axis, at the opening's height
    a = g["axis"]
    p = g["p"] - 8.0 * a - cam.lever
    yaw = math.atan2(a[1], a[0])
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    render = cam.render_pinhole()
    mx, my = cam.distort_map(render)
    sil = cv2.remap(rp.silhouette_render(cam, p, R, rp.gate_triangles([g]), render), mx, my, cv2.INTER_LINEAR) > 127
    lab = gt_corners.Labeller(cam, [g]).frame(lambda t: (p, R), 0.0)[0]
    outer = np.zeros(sil.shape, np.uint8)
    cv2.fillConvexPoly(outer, np.round(lab["uv"][4:]).astype(np.int32), 1)
    inner = np.zeros(sil.shape, np.uint8)
    cv2.fillConvexPoly(inner, np.round(lab["uv"][:4]).astype(np.int32), 1)
    ring = outer.astype(bool) & ~inner.astype(bool)
    iou = (sil & ring).sum() / (sil | ring).sum()
    # head-on at 8 m: the panel's ring is the silhouette but for the 4.4 cm stand's feet and the
    # depth's sliver at the edges (measured 0.96 here); the opening stays open
    assert iou > 0.93, iou
    # the opening seen through: the FAR face's inner square (the near face's frames the 10 cm deep
    # walls too: 4.4 % of it at 8 m) is open but for the mask's edge pixels
    back = gt_corners.Labeller(cam, [g], face="back").frame(lambda t: (p, R), 0.0)[0]
    hole = np.zeros(sil.shape, np.uint8)
    cv2.fillConvexPoly(hole, np.round(back["uv"][:4]).astype(np.int32), 1)
    # (one pixel round a 237 px square is 1.7 %: the rasterised rims meet; measured 1.1 %)
    assert sil[hole.astype(bool)].mean() < 0.02, sil[hole.astype(bool)].mean()
    assert 0.02 < sil[inner.astype(bool)].mean() < 0.07, sil[inner.astype(bool)].mean()
