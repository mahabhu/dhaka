#!/usr/bin/env python3
"""Rebuild the two cropped "Town of Dacca and Surroundings" maps (17.pdf, pp. 25-26)
into one north-up, colour-inverted, upscaled image, leaving the missing strip
between the two halves as a gap.

Fully deterministic: no randomness, no learned/AI models.  Only poppler
(pdftoppm), numpy, scipy and Pillow.

Pipeline
  1. Render pp. 25 and 26 of 17.pdf at their native 300 dpi (the embedded
     scans are 1-bit JBIG2 at 300 dpi) and binarise.
  2. Rotate 90 deg counter-clockwise (the map is printed sideways; the title
     on p. 26 reads top-to-bottom).  After this p. 26 is the WEST half
     (Hazaribagh, Pilkhana, Lalbagh, title) and p. 25 the EAST half
     (old city, Nawabpur Rd, Sadarghat, Wari).
  3. Invert: the photocopies are white-on-black; output is black-on-white.
  4. Remove scan artefacts only: the black page margins and the binder-hole
     strip (large solid blobs touching the page edge or in the hole band).
  5. Place both halves in one frame.  Each half was registered to the
     c.1924 "DACCA" map in 24.pdf (scale 1:28 000) with a similarity
     transform found by chamfer matching (see --refit), which gives both the
     north-up rotation and the east-west gap between the halves.  Check:
     the relative rotation it finds between the halves (3.2 deg) agrees
     with the tilt of the printed map frame line on each page (3.4 deg).
  6. Enhance: upscale (default x3) with bilinear resampling of the
     bitmap, a light Gaussian to remove the staircase edges, and a steep
     sigmoid to make strokes crisp again.  Its threshold sits slightly
     below 50%, so thin dotted lines and small lettering thicken a little.

Usage
  python3 merge_17_maps.py                 # writes 17_map_merged.png
  python3 merge_17_maps.py --scale 2 -o out.png
  python3 merge_17_maps.py --refit         # recompute registration vs 24.pdf
"""
import argparse
import math
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
PDF17 = os.path.join(HERE, "17.pdf")
PDF24 = os.path.join(HERE, "24.pdf")

# Registration of each half (pixel coords of the rotated 300-dpi half, see
# load_half) into pixel coords of the 24.pdf scan:  P24 = s * R(theta) * p + t
# Obtained with --refit (chamfer matching against the 24.pdf line work).
FIT = {
    "west": dict(page=26, s=1.167, theta=0.1, tx=-828.0, ty=334.0),
    "east": dict(page=25, s=1.173, theta=3.3, tx=1542.0, ty=379.0),
}
# 24.pdf scale bar: 2000 yards = 1158 px  ->  metres per 24.pdf pixel
M_PER_REF_PX = 2000 * 0.9144 / 1158.0

NODATA = 225   # grey used for the gap / outside both sheets
MAP_ROWS = 1760  # the map occupies the top 1760 rows of the 300-dpi page


# --------------------------------------------------------------------------
def render_page(pdf, page, dpi, tmp):
    base = os.path.join(tmp, f"p{page}")
    subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(dpi),
                    "-gray", "-png", "-singlefile", pdf, base], check=True)
    return np.array(Image.open(base + ".png").convert("L"))


def load_half(page, tmp):
    """Return (ink, data_mask) for one half, rotated so north is up.
    ink is bool, True = map ink (black after inversion)."""
    g = render_page(PDF17, page, 300, tmp)[:MAP_ROWS]
    # scan is white-on-black: map ink = bright pixels, which become black
    # after inversion (as do the white page surround and binder holes).
    black_after_invert = g >= 128
    a = np.rot90(black_after_invert, 1)  # 90 deg counter-clockwise

    # content rectangle: rows/cols that are not mostly black margin
    col = a[300:2200].mean(0)
    row = a[:, 300:1500].mean(1)
    cx = np.nonzero(col < 0.5)[0]
    ry = np.nonzero(row < 0.5)[0]
    x0, x1, y0, y1 = cx[0] + 2, cx[-1] - 2, ry[0] + 2, ry[-1] - 2
    data = np.zeros_like(a)
    data[y0:y1, x0:x1] = True

    # artefacts = solid black blobs (opening with a 21x21 square keeps only
    # areas at least that thick) that touch the page edge or sit in the
    # binder-hole band near the bottom.  Thin map line work never survives.
    solid = ndimage.binary_opening(a, structure=np.ones((21, 21), bool))
    lab, n = ndimage.label(solid)
    kill = np.zeros_like(a)
    H, W = a.shape
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        touches = (sl[0].start <= y0 + 5 or sl[0].stop >= y1 - 5 or
                   sl[1].start <= x0 + 5 or sl[1].stop >= x1 - 5)
        in_holes = sl[0].start > H - 200
        if touches or in_holes:
            kill |= lab == i
    kill = ndimage.binary_dilation(kill, iterations=8)
    ink = a & data & ~kill
    return ink, data


def fitted_affine(f):
    c, s = math.cos(math.radians(f["theta"])), math.sin(math.radians(f["theta"]))
    A = f["s"] * np.array([[c, -s], [s, c]])
    return A, np.array([f["tx"], f["ty"]])


# --------------------------------------------------------------------------
def build(out_path, U):
    with tempfile.TemporaryDirectory() as tmp:
        halves = {k: load_half(v["page"], tmp) for k, v in FIT.items()}

    # output frame: 24.pdf coords / s_out * U   (s_out = mean scale, so the
    # output keeps the 17.pdf pixel size, times the upscale factor U)
    s_out = np.mean([f["s"] for f in FIT.values()])
    k = U / s_out  # output px per 24.pdf px

    # bounding box of both halves in 24.pdf coords
    corners = []
    for name, (ink, data) in halves.items():
        A, t = fitted_affine(FIT[name])
        ys, xs = np.nonzero(data)
        for x, y in [(xs.min(), ys.min()), (xs.max(), ys.min()),
                     (xs.min(), ys.max()), (xs.max(), ys.max())]:
            corners.append(A @ np.array([x, y]) + t)
    corners = np.array(corners)
    margin = 20
    org = corners.min(0) - margin / k
    Wout, Hout = np.ceil((corners.max(0) - org) * k + margin).astype(int)
    canvas = np.full((Hout, Wout), NODATA, np.uint8)
    print(f"output {Wout}x{Hout} px (upscale x{U})")

    edges = {}
    for name, (ink, data) in halves.items():
        A, t = fitted_affine(FIT[name])
        # output (row, col) -> 24 coords -> half (row, col)
        # P24 = org + [col,row]/k ;  p = A^-1 (P24 - t)
        Ainv = np.linalg.inv(A)
        M_xy = Ainv / k                         # maps [col,row] -> [x,y]
        off_xy = Ainv @ (org - t)
        # scipy works in (row, col) order
        M = np.array([[M_xy[1, 1], M_xy[1, 0]], [M_xy[0, 1], M_xy[0, 0]]])
        off = np.array([off_xy[1], off_xy[0]])
        # only process this half's bounding box in the output
        ys, xs = np.nonzero(data)
        cs = np.array([(A @ np.array([x, y]) + t - org) * k
                       for x, y in [(xs.min(), ys.min()), (xs.max(), ys.min()),
                                    (xs.min(), ys.max()), (xs.max(), ys.max())]])
        c0, r0 = np.floor(cs.min(0)).astype(int) - 2
        c1, r1 = np.ceil(cs.max(0)).astype(int) + 2
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(c1, Wout), min(r1, Hout)
        off_box = off + M @ np.array([r0, c0])
        shape = (r1 - r0, c1 - c0)
        v = ndimage.affine_transform(ink.astype(np.float32), M, off_box, shape,
                                     order=1, cval=0.0)
        m = ndimage.affine_transform(data.astype(np.float32), M, off_box, shape,
                                     order=1, cval=0.0) > 0.5
        # enhancement: de-staircase + crisp, slightly bolder strokes
        v = ndimage.gaussian_filter(v, sigma=0.45 * U)
        v = 1.0 / (1.0 + np.exp(-(v - 0.40) / 0.07))
        img = np.clip(255.0 * (1.0 - v), 0, 255).astype(np.uint8)
        region = canvas[r0:r1, c0:c1]
        region[m] = np.minimum(np.where(region[m] == NODATA, 255, region[m]), img[m])
        cols = np.nonzero(m.any(0))[0]
        edges[name] = (c0 + cols[0], c0 + cols[-1])

    Image.fromarray(canvas).save(out_path, optimize=True)
    gap_px = edges["east"][0] - edges["west"][1]
    gap_m = gap_px / k * M_PER_REF_PX
    print(f"wrote {out_path}")
    print(f"east-west gap between sheets (nearest edges): {gap_px} output px "
          f"= {gap_px / U:.0f} px at 300 dpi ~ {gap_m:.0f} m on the ground")


# --------------------------------------------------------------------------
def refit():
    """Chamfer-match each half against the dark line work of 24.pdf."""
    import itertools
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-png", PDF24, os.path.join(tmp, "r")], check=True)
        ref = np.array(Image.open(os.path.join(tmp, "r-000.png")).convert("L"))
        halves = {k: load_half(v["page"], tmp) for k, v in FIT.items()}
    dark = ref < 110
    dark[:, :60] = False
    dark[:, 3330:] = False
    D = ndimage.distance_transform_edt(~dark)

    def score(xs, ys, s, th, tx, ty):
        c, sn = math.cos(math.radians(th)), math.sin(math.radians(th))
        X = s * (c * xs - sn * ys) + tx
        Y = s * (sn * xs + c * ys) + ty
        ins = (X > 70) & (X < 3320) & (Y > 20) & (Y < 3150)
        if ins.sum() < 0.3 * len(xs):
            return 1e9
        d = ndimage.map_coordinates(D, [Y[ins], X[ins]], order=1)
        return np.minimum(d, 12.0).mean()

    boxes = {"east": (60, 110, 1730, 2250), "west": (400, 110, 1730, 1750)}
    for name, (ink, _) in halves.items():
        x0, y0, x1, y1 = boxes[name]
        m = np.zeros_like(ink)
        m[y0:y1, x0:x1] = ink[y0:y1, x0:x1]
        ys, xs = np.nonzero(m)
        idx = np.arange(0, len(xs), max(1, len(xs) // 40000))
        xs, ys = xs[idx].astype(float), ys[idx].astype(float)
        f = FIT[name]
        best = [f["s"], f["theta"], f["tx"], f["ty"]]
        for rng, st in [((0.08, 4, 300, 150), (0.04, 1, 20, 20)),
                        ((0.02, 1, 30, 30), (0.01, 0.5, 6, 6)),
                        ((0.006, 0.3, 8, 8), (0.003, 0.1, 2, 2))]:
            grids = [np.arange(b - r, b + r + 1e-9, sp) for b, r, sp in zip(best, rng, st)]
            best = list(min(itertools.product(*grids), key=lambda p: score(xs, ys, *p)))
        print(name, "s=%.3f theta=%.1f tx=%.0f ty=%.0f" % tuple(best),
              "score=%.3f" % score(xs, ys, *best))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=os.path.join(HERE, "17_map_merged.png"))
    ap.add_argument("--scale", type=int, default=3, help="upscale factor (default 3)")
    ap.add_argument("--refit", action="store_true", help="re-run registration against 24.pdf")
    a = ap.parse_args()
    if a.refit:
        refit()
    else:
        build(a.out, a.scale)
