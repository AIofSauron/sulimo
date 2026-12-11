"""refine_quad_edges (DET_EDGE_REFINE) on synthetic gates: the corners it returns
must sit on the TRUE edges of a blurred red ring where the mask's contour
vertices do not, for the outer border and for the opening alike, and it must
refuse an image that has no edge to find.

    python flight_client/test_edge_refine.py          # plain script, no pytest needed
"""
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import params                                  # noqa: E402
params.override({"DET_CALIB": False}, "test_edge_refine")      # the sim pinhole: no distortion, deterministic
import gate_detector as gd  # noqa: E402

fails = []


def check(cond, name, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("  " + str(detail) if detail != "" else ""))
    if not cond:
        fails.append(name)


UP = 4   # oversampling of the renderer: edges land on quarter-pixel positions


def raster_poly(quad):
    """fillPoly vertices (in the UPx image) whose filled area has its EDGES at
    the given quad, in OpenCV's coordinate convention (pixel centres at integer
    coordinates, so pixel j spans j-0.5 .. j+0.5). fillPoly fills the vertex
    pixels inclusively, so the polygon is shrunk by half an up-pixel on every
    side about its centre. Returns (vertices, effective quad): the vertices are
    integers on the up-grid, so the edges actually drawn can sit up to an
    eighth of a pixel from the request; the effective quad is where they are."""
    q = np.asarray(quad, float)
    c = q.mean(axis=0)
    sgn = np.sign(q - c)
    pts = np.round((q + 0.5) * UP - 0.5 * sgn)
    effective = (pts + 0.5 * sgn) / UP - 0.5
    return pts.astype(np.int32), effective


def render_ring(outer, inner, size=(540, 960), blur=2.5, bg=(60, 70, 65), red=(20, 40, 210)):
    """A red square ring on a grey background, both quads (TL,TR,BR,BL) as the
    true EDGE positions in OpenCV pixel coordinates, rendered 4x oversampled
    then box-downsampled and Gaussian-blurred, so the edges sit at sub-pixel
    positions."""
    img = np.zeros((size[0] * UP, size[1] * UP, 3), np.uint8)
    img[:] = bg
    po, outer_eff = raster_poly(outer)
    pi, inner_eff = raster_poly(inner)
    cv2.fillPoly(img, [po], red)
    cv2.fillPoly(img, [pi], bg)
    img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return img, outer_eff, inner_eff


def square(cx, cy, half, rot_deg=0.0):
    c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    pts = np.array([[-half, -half], [half, -half], [half, half], [-half, half]], float)
    return pts @ np.array([[c, -s], [s, c]]).T + np.array([cx, cy])


def contour_corners(img, hole=False):
    mask = gd._red_gate_mask(img)
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    hier = hier[0]
    want = [c for c, h in zip(contours, hier) if (h[3] != -1) == hole]
    best = max(want, key=cv2.contourArea)
    return gd.quad_corners_from_contour(best).astype(float)


def corner_err(q, truth):
    return float(np.max(np.linalg.norm(np.asarray(q, float) - truth, axis=1)))


# ---- 1. axis-aligned ring, moderate blur: the refined corners hit the truth
img, outer, inner = render_ring(square(480.0, 270.0, 150.25), square(480.0, 270.0, 82.75))
coarse = contour_corners(img)
coarse_in = contour_corners(img, hole=True)
ref = gd.refine_quad_edges(img, coarse, red_inside=True)
ref_in = gd.refine_quad_edges(img, coarse_in, red_inside=False)
check(ref is not None, "outer: refinement produced corners")
check(ref_in is not None, "opening: refinement produced corners")
if ref is not None:
    check(corner_err(ref, outer) < 0.35, "outer: refined corners within 0.35 px of the truth",
          "max %.2f px (contour corners were %.2f px off)" % (corner_err(ref, outer), corner_err(coarse, outer)))
    check(corner_err(coarse, outer) > corner_err(ref, outer), "outer: refinement beats the contour vertices")
if ref_in is not None:
    check(corner_err(ref_in, inner) < 0.35, "opening: refined corners within 0.35 px of the truth",
          "max %.2f px (contour corners were %.2f px off)" % (corner_err(ref_in, inner), corner_err(coarse_in, inner)))

# ---- 2. the mask is fat: a low threshold on a wide blur moves the contour but not the edge
img_fat, _, _ = render_ring(outer, inner, blur=4.0, red=(10, 30, 255))
coarse_fat = contour_corners(img_fat)
ref_fat = gd.refine_quad_edges(img_fat, coarse_fat, red_inside=True)
check(ref_fat is not None and corner_err(ref_fat, outer) < 0.6,
      "wide blur (4 px): refined corners within 0.6 px where the contour's are further out",
      "refined %.2f px, contour %.2f px" % (corner_err(ref_fat, outer) if ref_fat is not None else -1, corner_err(coarse_fat, outer)))

# ---- 3. a rotated, smaller ring (a gate seen at an angle, far)
img_r, outer_r, inner_r = render_ring(square(620.0, 300.0, 48.4, rot_deg=7.0),
                                      square(620.0, 300.0, 26.6, rot_deg=7.0), blur=1.5)
coarse_r = contour_corners(img_r)
ref_r = gd.refine_quad_edges(img_r, coarse_r, red_inside=True)
check(ref_r is not None and corner_err(ref_r, outer_r) < 0.35, "rotated 97 px ring: refined corners within 0.35 px",
      "refined %.2f px, contour %.2f px" % (corner_err(ref_r, outer_r) if ref_r is not None else -1, corner_err(coarse_r, outer_r)))

# ---- 4. rounded physical corners: the line intersection recovers the sharp corner
img_round = np.zeros((540 * UP, 960 * UP, 3), np.uint8)
img_round[:] = (60, 70, 65)
o, outer_round = raster_poly(outer)
cv2.fillPoly(img_round, [o], (20, 40, 210))
r_px = 12 * UP
for (x, y), (sx, sy) in zip(o, [(1, 1), (-1, 1), (-1, -1), (1, -1)]):   # cut and re-round each corner
    cv2.rectangle(img_round, (x, y), (x + sx * r_px, y + sy * r_px), (60, 70, 65), -1)
    cv2.circle(img_round, (x + sx * r_px, y + sy * r_px), r_px, (20, 40, 210), -1)
cv2.fillPoly(img_round, [raster_poly(inner)[0]], (60, 70, 65))
img_round = cv2.GaussianBlur(cv2.resize(img_round, (960, 540), interpolation=cv2.INTER_AREA), (0, 0), 2.0)
coarse_round = contour_corners(img_round)
ref_round = gd.refine_quad_edges(img_round, coarse_round, red_inside=True)
check(ref_round is not None and corner_err(ref_round, outer_round) < 0.5,
      "12 px corner radius: refined corners recover the sharp corner within 0.5 px",
      "refined %.2f px, contour %.2f px" % (corner_err(ref_round, outer_round) if ref_round is not None else -1, corner_err(coarse_round, outer_round)))

# ---- 5. nothing to find: a uniform image
blank = np.full((540, 960, 3), (60, 70, 65), np.uint8)
check(gd.refine_quad_edges(blank, coarse, red_inside=True) is None, "uniform image: returns None")

# ---- 6. the observe() hook: with the flag on, the published method says so and the pose moves toward the truth
gd.DET_EDGE_REFINE = True
det = gd.GateDetector()
dets = [d for d in det.detect(img) if d.contour is not None and not d.clipped]
check(len(dets) >= 1, "synthetic ring is detected")
if dets:
    obs = det._observe_impl(max(dets, key=lambda d: d.area or 0), img_bgr=img)
    check(obs is not None and "+edges" in obs.method, "observe(): method carries +edges", obs.method if obs else None)
    if obs is not None and obs.corners_px is not None:
        check(corner_err(obs.corners_px, outer) < 0.35, "observe(): published corners are the refined ones",
              "%.2f px" % corner_err(obs.corners_px, outer))
gd.DET_EDGE_REFINE = False

print()
if fails:
    print("FAILURES: " + ", ".join(fails))
    sys.exit(1)
print("ALL PASS")
