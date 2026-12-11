#!/usr/bin/env python3
"""The venue look's geometry and its measurement helpers, by the numbers.

    python3 -m pytest -q tools/ros2/test_venue.py
"""
import base64
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import venue_assets as va  # noqa: E402
import venue_measure as vm  # noqa: E402

O, I, D = 2.69875 / 2, 1.4986 / 2, 0.10
FACE_AREA = (2 * O) ** 2 - (2 * I) ** 2          # 5.03745 m2 on each side


def area(pos, idx):
    p = np.asarray(pos)[np.asarray(idx).reshape(-1, 3)]
    return float(0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum())


class Gate(unittest.TestCase):
    def setUp(self):
        self.m = va.gate_mesh(stand=True)

    def test_face_area_both_sides(self):
        pos, nor, tex, idx = self.m.prims["face"]
        self.assertAlmostEqual(area(pos, idx), 2 * FACE_AREA, places=9)
        self.assertAlmostEqual(FACE_AREA, 5.03745, places=5)

    def test_edges_are_both_perimeters_times_depth(self):
        pos, nor, tex, idx = self.m.prims["edge"]
        self.assertAlmostEqual(area(pos, idx), (8 * O + 8 * I) * D, places=9)      # 1.6789 m2

    def test_winding_matches_normals(self):
        for name, (pos, nor, tex, idx) in self.m.prims.items():
            p, n = np.asarray(pos), np.asarray(nor)
            t = np.asarray(idx).reshape(-1, 3)
            c = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            self.assertTrue(np.all(np.einsum("ij,ij->i", c, n[t[:, 0]]) > 0), name)

    def test_print_reads_from_the_approach(self):
        # the -x face (seen from -x, looking +x: its right is -y): the texture's left edge (u 0) at +y
        pos, nor, tex, idx = self.m.prims["face"]
        p, n, t = np.asarray(pos), np.asarray(nor), np.asarray(tex)
        front = n[:, 0] < 0
        left = front & (np.abs(t[:, 0]) < 1e-9)
        self.assertTrue(np.allclose(p[left, 1], O))
        self.assertTrue(np.allclose(p[left & (np.abs(t[:, 1]) < 1e-9), 2], O))     # texture top = up

    def test_opening_uv_is_never_used(self):
        pos, nor, tex, idx = self.m.prims["face"]
        t = np.asarray(tex)
        lo, hi = 0.5 - I / (2 * O), 0.5 + I / (2 * O)
        inside = (t[:, 0] > lo + 1e-9) & (t[:, 0] < hi - 1e-9) & (t[:, 1] > lo + 1e-9) & (t[:, 1] < hi - 1e-9)
        self.assertFalse(inside.any())

    def test_stand_height(self):
        pos, _n, _t, _i = self.m.prims["stand"]
        z = np.asarray(pos)[:, 2]
        self.assertAlmostEqual(z.min(), -O - 0.04445, places=9)
        self.assertAlmostEqual(z.max(), -O, places=9)
        self.assertNotIn("stand", va.gate_mesh(stand=False).prims)


class Backdrop(unittest.TestCase):
    def test_inward(self):
        pos, nor, tex, idx = va.sphere_mesh(32, 16).prims["backdrop"]
        p, n = np.asarray(pos), np.asarray(nor)
        self.assertTrue(np.allclose(np.einsum("ij,ij->i", p, n), -1.0))
        t = np.asarray(idx).reshape(-1, 3)
        c = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        big = np.linalg.norm(c, axis=1) > 1e-12                       # the poles' degenerate ones aside
        self.assertTrue(np.all(np.einsum("ij,ij->i", c[big], n[t[big, 0]]) > 0))

    def test_panorama_mapping(self):
        # u 0.5 is north (Gazebo +x), u 0.75 east (Gazebo -y), v 0 straight up
        pos, nor, tex, idx = va.sphere_mesh(32, 16).prims["backdrop"]
        p, t = np.asarray(pos), np.asarray(tex)
        k = np.argmin(np.abs(t[:, 0] - 0.5) + np.abs(t[:, 1] - 0.5))
        self.assertTrue(np.allclose(p[k], [1, 0, 0], atol=1e-9))
        k = np.argmin(np.abs(t[:, 0] - 0.75) + np.abs(t[:, 1] - 0.5))
        self.assertTrue(np.allclose(p[k], [0, -1, 0], atol=1e-9))


class Gltf(unittest.TestCase):
    def test_round_trip(self):
        d = tempfile.mkdtemp()
        m = va.gate_mesh()
        path = os.path.join(d, "g.gltf")
        va.write_gltf(path, m, {"face": {"_tex": 0}, "edge": {}, "stand": {}}, ["t.png"])
        doc = json.load(open(path))
        blob = base64.b64decode(doc["buffers"][0]["uri"].split(",", 1)[1])
        self.assertEqual(len(blob), doc["buffers"][0]["byteLength"])
        prim = doc["meshes"][0]["primitives"][0]
        acc = doc["accessors"][prim["attributes"]["POSITION"]]
        self.assertEqual(acc["count"], len(m.prims["face"][0]))          # 4 members x 2 faces x 4 corners
        self.assertEqual(acc["count"], 32)
        self.assertAlmostEqual(acc["max"][1], O, places=5)
        self.assertEqual(doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"], {"index": 0})


class Measure(unittest.TestCase):
    def test_bar_points_on_members_with_margin(self):
        pts = vm.bar_points()
        a = np.abs(pts)
        on = (a.max(1) >= I + 0.1 * vm.BAR_W - 1e-12) & (a.max(1) <= O - 0.1 * vm.BAR_W + 1e-12)
        self.assertTrue(on.all())
        self.assertEqual(len(pts), 2 * (40 * 10) * 2)       # 4 members x 40 x 10

    def test_hue_median_wraps_at_red(self):
        self.assertEqual(vm.hue_median([178, 179, 2, 3, 4]), 2.0)
        self.assertEqual(vm.hue_median([176, 177, 178, 1, 2]), 178.0)

    def test_homography_maps_face_to_quad(self):
        import cv2
        quad = np.array([[100, 100], [300, 110], [290, 320], [95, 300]], float)
        H = vm.homography(quad.reshape(-1), "outer")
        got = cv2.perspectiveTransform(vm.face_square(O).reshape(-1, 1, 2), H).reshape(-1, 2)
        self.assertTrue(np.allclose(got, quad, atol=1e-6))
        Hi = vm.homography(quad.reshape(-1), "inner")       # the same quad as the OPENING: outer grows
        out = cv2.perspectiveTransform(vm.face_square(O).reshape(-1, 1, 2), Hi).reshape(-1, 2)
        self.assertGreater(np.ptp(out[:, 0]), 1.7 * np.ptp(quad[:, 0]))
        self.assertIsNone(vm.homography(quad.reshape(-1), ""))

    def test_euler(self):
        R = vm.rot_ned_frd(0.0, 0.0, math.radians(90))
        self.assertTrue(np.allclose(R @ [1, 0, 0], [0, 1, 0]))            # yaw 90: nose east
        R = vm.rot_ned_frd(0.0, math.radians(10), 0.0)
        self.assertAlmostEqual((R @ [1, 0, 0])[2], -math.sin(math.radians(10)))   # pitch up: nose up (-down)


if __name__ == "__main__":
    unittest.main(verbosity=2)


def test_sign_panel_stands_on_the_floor_both_faces():
    import venue_assets as va
    m = va.sign_mesh(1.2, 0.9)
    pos, nor, tex, idx = m.prims["sign"]
    P = np.asarray(pos, float).reshape(-1, 3)
    assert len(P) == 8, len(P)
    assert np.allclose([P[:, 1].min(), P[:, 1].max(), P[:, 2].min(), P[:, 2].max()], [-0.6, 0.6, 0.0, 0.9]), P
    N = np.asarray(nor, float).reshape(-1, 3)
    assert sorted(set(np.round(N[:, 0]).astype(int))) == [-1, 1], N
