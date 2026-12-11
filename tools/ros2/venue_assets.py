#!/usr/bin/env python3
"""The sim's venue look as glTF 2.0: the PQ1 gate as a PBR mesh with the measured print, and the
venue backdrop as an inward-facing sphere carrying the panorama (venue_measure.py writes both
inputs; gazebo_world.py --look venue places the meshes).

    python3 tools/ros2/venue_assets.py --venue tools/ros2/venue

writes, in the venue directory:

  gate.gltf        one gate on its stand, the opening's centre at the origin, x the through-axis
                   (the course's direction), y left, z up (a Gazebo model frame):
                     * the panel: 2.69875 m square, a 1.4986 m opening, 0.10 m deep (the map's
                       _README and gt_corners.py); both faces carry gate_face.png -- the print as
                       it reads from the approach on the -x face (the face the course meets) and
                       as it reads from behind on the +x face (NOT KNOWN: no run has looked at a
                       gate's back face close enough to say what is printed there);
                     * the panel's edges: the print's colour (the edge catches the ceiling light
                       in 0185's frames as a pale line);
                     * the stand: two feet 1.75 in (0.04445 m) high under the bottom member, 0.60 m
                       along the through-axis, 0.08 m wide, near black;
                     PBR metallic-roughness: metallic 0, roughness 0.8, the base colour the
                     texture (sRGB, the measured medians of 0185's matched sightings).
  gate_top.gltf    the same panel without the stand: gate 9's top frame, stacked directly on the
                   bottom one (top opening 4.093 m, the bottom's 1.394 m: 2.699 m apart, a frame).
  backdrop.gltf    a UV sphere (radius 1 m: the world scales it), normals and winding inward, the
                   panorama as its EMISSIVE texture over a black base colour, so it shows the
                   venue's own lit colours whatever the scene's lights do.
"""
import argparse
import base64
import json
import math
import os
import struct
import sys

import numpy as np

OUT_H = 2.69875 / 2.0
IN_H = 1.4986 / 2.0
DEPTH = 0.10
STAND_H = 1.75 * 0.0254
ROUGHNESS = 0.8


class Mesh:
    """Triangles grouped by material: positions, normals, uvs, indices per primitive."""

    def __init__(self):
        self.prims = {}

    def quad(self, mat, P, n, uv):
        """A quad P[0..3] with outward normal n; wound counter-clockwise seen from n's side."""
        P = np.asarray(P, float)
        n = np.asarray(n, float)
        if np.dot(np.cross(P[1] - P[0], P[2] - P[0]), n) < 0:
            P, uv = P[::-1], uv[::-1]
        pos, nor, tex, idx = self.prims.setdefault(mat, ([], [], [], []))
        b = len(pos)
        pos.extend(P.tolist())
        nor.extend([n.tolist()] * 4)
        tex.extend([list(t) for t in uv])
        idx.extend([b, b + 1, b + 2, b, b + 2, b + 3])

    def box(self, mat, lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        for ax in range(3):
            for side, val in ((-1, lo[ax]), (1, hi[ax])):
                o = [i for i in range(3) if i != ax]
                P = []
                for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = np.zeros(3)
                    p[ax] = val
                    p[o[0]] = (lo, hi)[a][o[0]]
                    p[o[1]] = (lo, hi)[b][o[1]]
                    P.append(p)
                n = np.zeros(3)
                n[ax] = side
                self.quad(mat, P, n, [(0, 0), (1, 0), (1, 1), (0, 1)])


def face_uv(u, v):
    """Face metres (u right, v up, as read) -> glTF texture coordinates (origin top left)."""
    return (u / (2 * OUT_H) + 0.5, 0.5 - v / (2 * OUT_H))


MEMBERS = (((-OUT_H, OUT_H), (IN_H, OUT_H)), ((-OUT_H, OUT_H), (-OUT_H, -IN_H)),
           ((-OUT_H, -IN_H), (-IN_H, IN_H)), ((IN_H, OUT_H), (-IN_H, IN_H)))


def gate_mesh(stand=True):
    m = Mesh()
    x0, x1 = -DEPTH / 2, DEPTH / 2
    for (ua, ub), (va, vb) in MEMBERS:
        corners = [(ua, va), (ub, va), (ub, vb), (ua, vb)]
        # the -x face, read from the approach: its right is -y
        m.quad("face", [(x0, -u, v) for u, v in corners], (-1, 0, 0), [face_uv(u, v) for u, v in corners])
        # the +x face, read from behind: its right is +y
        m.quad("face", [(x1, u, v) for u, v in corners], (1, 0, 0), [face_uv(u, v) for u, v in corners])
    for h, sgn in ((OUT_H, 1), (IN_H, -1)):           # the outer border (normals out), the opening (in)
        for ax, s in ((1, 1), (1, -1), (2, 1), (2, -1)):
            n = np.zeros(3)
            n[ax] = s * sgn
            o = 3 - ax                                 # the other in-plane axis
            P = []
            for xa, ta in ((x0, -1), (x1, -1), (x1, 1), (x0, 1)):
                p = np.zeros(3)
                p[0] = xa
                p[ax] = s * h
                p[o] = ta * h
                P.append(p)
            m.quad("edge", P, n, [(0, 0)] * 4)
    if stand:
        for s in (1, -1):
            y = s * (OUT_H - 0.12)
            m.box("stand", (-0.30, y - 0.04, -OUT_H - STAND_H), (0.30, y + 0.04, -OUT_H))
    return m


def sphere_mesh(n_az=128, n_el=64):
    """A unit UV sphere seen from inside: the equirectangular panorama's u = azimuth from north
    (-180 at the left edge, east to the right), v = elevation (+90 at the top). Gazebo's world is
    x north, y west, z up."""
    m = Mesh()
    pos, nor, tex, idx = m.prims.setdefault("backdrop", ([], [], [], []))
    for j in range(n_el + 1):
        el = math.pi / 2 - math.pi * j / n_el
        for i in range(n_az + 1):
            az = -math.pi + 2 * math.pi * i / n_az
            north, east, up = math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)
            pos.append([north, -east, up])
            nor.append([-north, east, -up])
            tex.append([i / n_az, j / n_el])
    for j in range(n_el):
        for i in range(n_az):
            a = j * (n_az + 1) + i
            b, c, d = a + 1, a + n_az + 1, a + n_az + 2
            # inward: counter-clockwise seen from the centre
            idx.extend([a, c, b, b, c, d])
    return m


def write_gltf(path, mesh, materials, images):
    """mesh: Mesh; materials: {name: glTF material dict, with "_tex": image index for the base colour
    or "_emissive": image index}; images: [file names, relative to the .gltf]."""
    blob = bytearray()
    accessors, views, prims = [], [], []
    mat_names = list(materials)

    def add(arr, comp, typ, target, minmax=False):
        a = np.ascontiguousarray(arr, dtype=np.float32 if comp == 5126 else np.uint32)
        while len(blob) % 4:
            blob.append(0)
        off = len(blob)
        blob.extend(a.tobytes())
        views.append({"buffer": 0, "byteOffset": off, "byteLength": a.nbytes, "target": target})
        acc = {"bufferView": len(views) - 1, "componentType": comp, "count": int(a.shape[0]), "type": typ}
        if minmax:
            acc["min"], acc["max"] = a.min(0).tolist(), a.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    for name, (pos, nor, tex, idx) in mesh.prims.items():
        p = add(np.array(pos), 5126, "VEC3", 34962, True)
        n = add(np.array(nor), 5126, "VEC3", 34962)
        t = add(np.array(tex), 5126, "VEC2", 34962)
        i = add(np.array(idx), 5125, "SCALAR", 34963)
        prims.append({"attributes": {"POSITION": p, "NORMAL": n, "TEXCOORD_0": t}, "indices": i,
                      "material": mat_names.index(name)})
    mats = []
    for name in mat_names:
        d = dict(materials[name])
        pbr = d.setdefault("pbrMetallicRoughness", {})
        if "_tex" in d:
            pbr["baseColorTexture"] = {"index": d.pop("_tex")}
        if "_emissive" in d:
            d["emissiveTexture"] = {"index": d.pop("_emissive")}
        d["name"] = name
        mats.append(d)
    doc = {"asset": {"version": "2.0", "generator": "aigp tools/ros2/venue_assets.py"},
           "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": prims}], "materials": mats,
           "accessors": accessors, "bufferViews": views,
           "buffers": [{"byteLength": len(blob),
                        "uri": "data:application/octet-stream;base64," + base64.b64encode(bytes(blob)).decode()}]}
    if images:
        doc["images"] = [{"uri": u} for u in images]
        doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        doc["textures"] = [{"sampler": 0, "source": i} for i in range(len(images))]
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh)


def srgb_to_linear(c):
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).tolist()


def build(venue, edge_look="print"):
    alb = json.load(open(os.path.join(venue, "gate_albedo.json"), encoding="utf-8"))
    edge = srgb_to_linear(alb["print_srgb"]) + [1.0]
    face = {"_tex": 0, "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": ROUGHNESS}}
    mats = {"face": face,
            "edge": ({"pbrMetallicRoughness": {"baseColorFactor": edge, "metallicFactor": 0.0, "roughnessFactor": ROUGHNESS}}
                     if edge_look == "print" else
                     # 0185's frames: a near gate's side edge reads as a saturated white bar
                     {"emissiveFactor": [1.0, 1.0, 1.0],
                      "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0,
                                               "roughnessFactor": ROUGHNESS}}),
            "stand": {"pbrMetallicRoughness": {"baseColorFactor": [0.02, 0.02, 0.02, 1.0], "metallicFactor": 0.0,
                                               "roughnessFactor": ROUGHNESS}}}
    write_gltf(os.path.join(venue, "gate.gltf"), gate_mesh(True), mats, ["gate_face.png"])
    write_gltf(os.path.join(venue, "gate_top.gltf"), gate_mesh(False), {k: mats[k] for k in ("face", "edge")},
               ["gate_face.png"])
    bd = {"backdrop": {"_emissive": 0, "emissiveFactor": [1.0, 1.0, 1.0],
                       "pbrMetallicRoughness": {"baseColorFactor": [0.0, 0.0, 0.0, 1.0], "metallicFactor": 0.0,
                                                "roughnessFactor": 1.0}}}
    write_gltf(os.path.join(venue, "backdrop.gltf"), sphere_mesh(), bd, ["venue_panorama.jpg"])
    n_signs = 0
    sj = os.path.join(venue, "signs.json")
    if os.path.exists(sj):
        for i, s in enumerate(json.load(open(sj, encoding="utf-8"))["signs"]):
            mat = {"sign": {"_tex": 0, "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": ROUGHNESS}}}
            write_gltf(os.path.join(venue, "signs", f"sign_{i:02d}.gltf"), sign_mesh(s["w"], s["h"]), mat,
                       [os.path.basename(s["texture"])])
            n_signs += 1
    print(f"venue_assets: gate.gltf, gate_top.gltf, backdrop.gltf, {n_signs} signs in {venue}")


def sign_mesh(w, h):
    """A floor sign (venue_measure.py signs): a w x h panel standing on the floor at the origin,
    its picture on the +x face as read from +x (right = +y) and on the -x face as read from -x."""
    m = Mesh()
    P = [(0.0, -w / 2, 0.0), (0.0, w / 2, 0.0), (0.0, w / 2, h), (0.0, -w / 2, h)]
    uv = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
    m.quad("sign", P, (1, 0, 0), uv)
    m.quad("sign", [(x - 0.005, -y, z) for x, y, z in P], (-1, 0, 0), uv)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--venue", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "venue"))
    ap.add_argument("--edge", choices=("print", "white"), default="print",
                    help="the panel's side edges: the print's colour (default), or lit white (the no_hole study)")
    a = ap.parse_args(argv)
    build(a.venue, a.edge)
    return 0


if __name__ == "__main__":
    sys.exit(main())
