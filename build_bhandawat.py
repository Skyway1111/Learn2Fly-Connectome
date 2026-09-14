"""Bhandawat 2007 Fig 6a digitized into data/bhandawat-2007/transform.parquet: per glomerulus
the paper's exponential fit of PN response against ORN response, sampled at the rates
`operating.transform` predicts, and the odour points, with the read drawn back onto the panels
in digitized.png as the check. Responses are peak 100 ms rates without baseline subtraction."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

D = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/"
FIGURE = D + "papers/bhandawat-2007/nihms175728f6.jpg"
OUT = D + "bhandawat-2007/transform.parquet"
OVERLAY = D + "bhandawat-2007/digitized.png"
# Per glomerulus panel: the y axis's column, the x axis's row, the x axis's right end and the
# y axis's top, in pixels of the PMC JPG; the "All glomeruli" panel is the union and is skipped.
PANELS = {
    "DL1": (62, 156, 190, 26), "DM1": (247, 156, 375, 26), "DM2": (434, 156, 560, 26),
    "DM3": (618, 156, 745, 26), "DM4": (62, 360, 190, 231), "VA2": (247, 360, 375, 231),
    "VM2": (434, 360, 560, 231),
}  # fmt: skip
INK = 110  # a pixel with every channel under this and no colour is black ink
NEUTRAL = 40  # the largest channel spread of ink; the marginal dots and their edges are coloured
LABEL_BELOW = (10, 24)  # the x-axis labels sit this far below the axis line, under the y labels
LABEL_LEFT = (30, 3)  # the y-axis labels sit this far left of the axis line
LABELS = (0.0, 100.0, 200.0)  # both axes, spikes per s, centred on their positions
DIGIT_GAP = 6  # px between the digits of one label, the 1 of 100 the widest; labels are 30 apart
ERODE = 3  # an erosion this wide removes the 2 px curve and the error bars and keeps the points
POINT_RADIUS = 4  # px, a point's footprint once its core is found
K_GRID = np.linspace(-0.15, 0.02, 171)  # the exponential's rate per spike/s, searched
INLIER_HZ = 6.0  # a pixel this close to the curve in PN spikes/s counts as the curve's
REFITS = 4
MIN_INLIERS = 80  # px on the curve a panel must give
RATES = (0.0, 25.0, 50.0, 100.0, 150.0, 200.0, 250.0)  # operating.TRANSFORM_HZ inside the axes


def ink(im: np.ndarray) -> np.ndarray:
    return (im < INK).all(-1) & (im.max(-1) - im.min(-1) < NEUTRAL)


def _groups(positions: np.ndarray) -> list[float]:
    """Centres of the runs of ink positions no more than DIGIT_GAP apart: one per label."""
    out, start = [], 0
    for i in range(1, positions.size + 1):
        if i == positions.size or positions[i] - positions[i - 1] > DIGIT_GAP:
            out.append(float(positions[start:i].mean()))
            start = i
    return out


def calibration(dark: np.ndarray, panel: tuple[int, int, int, int]) -> tuple[float, ...]:
    """px per spike/s and the 0 position on each axis, from the three centred labels."""
    ax_x, ax_y, right, top = panel
    band = dark[ax_y + LABEL_BELOW[0] : ax_y + LABEL_BELOW[1], ax_x - LABEL_LEFT[1] : right + 1]
    xs = _groups(np.flatnonzero(band.any(0)) + ax_x - LABEL_LEFT[1])
    band = dark[top - 6 : ax_y + 6, ax_x - LABEL_LEFT[0] : ax_x - LABEL_LEFT[1]]
    ys = _groups(np.flatnonzero(band.any(1)) + top - 6)
    if len(xs) != len(LABELS) or len(ys) != len(LABELS):
        msg = f"labels: x {xs}, y {ys}"
        raise ValueError(msg)
    sx, x0 = np.polyfit(LABELS, xs, 1)
    sy, y0 = np.polyfit(LABELS, ys[::-1], 1)  # the top label is the largest value
    return x0, sx, y0, sy


def points(dark: np.ndarray, panel: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The odour points' pixel centres (x, y) and the mask of their footprints."""
    ax_x, ax_y, right, top = panel
    inside = np.zeros_like(dark)
    inside[top : ax_y - 1, ax_x + 2 : right + 1] = True
    core = ndimage.binary_erosion(dark & inside, np.ones((ERODE, ERODE)))
    labels, n = ndimage.label(core)
    centres = np.array(ndimage.center_of_mass(core, labels, range(1, n + 1))).reshape(-1, 2)
    footprint = ndimage.binary_dilation(core, np.ones((2 * POINT_RADIUS + 1,) * 2))
    return centres[:, ::-1], footprint


def exponential(x: np.ndarray, y0: float, a: float, k: float) -> np.ndarray:
    return y0 + a * np.exp(k * x)


def curve(x: np.ndarray, y: np.ndarray) -> tuple[tuple[float, float, float], int]:
    """The paper's y0 + A exp(kx) through the ink pixels in spikes/s: k over K_GRID, y0 and A by
    least squares on the pixels within INLIER_HZ of the curve, refit REFITS times; the
    error bars lose to the curve on the inlier count."""
    best, best_n = None, -1
    for k in K_GRID:
        keep = np.ones(x.size, bool)
        for _ in range(REFITS):
            a, y0 = np.linalg.lstsq(np.stack((np.exp(k * x[keep]), np.ones(keep.sum())), 1),
                                    y[keep], rcond=None)[0]  # fmt: skip
            keep = np.abs(y - exponential(x, y0, a, k)) < INLIER_HZ
        if keep.sum() > best_n:
            best, best_n = (float(y0), float(a), float(k)), int(keep.sum())
    return best, best_n


def read(im: np.ndarray, name: str) -> tuple[pd.DataFrame, dict]:
    """One panel: the curve at RATES and the points, plus what the overlay draws."""
    panel = PANELS[name]
    dark = ink(im)
    x0, sx, y0, sy = calibration(dark, panel)
    centres, footprint = points(dark, panel)
    ax_x, ax_y, right, top = panel
    inside = np.zeros_like(dark)
    inside[top : ax_y - 1, ax_x + 2 : right + 1] = True
    py, px = np.nonzero(dark & inside & ~footprint)
    fit, n = curve((px - x0) / sx, (py - y0) / sy)
    if n < MIN_INLIERS:
        msg = f"{name}: {n} pixels on the curve"
        raise ValueError(msg)
    rates = np.array(RATES)
    sampled = np.maximum(exponential(rates, *fit), 0.0)  # a rate; DM4's fit crosses zero near 8 Hz
    rows = [(name, "curve", r, v) for r, v in zip(rates, sampled, strict=True)]
    rows += [(name, "point", (cx - x0) / sx, (cy - y0) / sy) for cx, cy in centres]
    df = pd.DataFrame(rows, columns=["glomerulus", "kind", "orn_hz", "pn_hz"])
    draw = {"fit": fit, "n": n, "cal": (x0, sx, y0, sy), "centres": centres, "panel": panel}
    return df, draw


def overlay(img: Image.Image, draws: dict[str, dict]) -> None:
    """The fitted curve in red and the points in blue on the figure, the read's check."""
    out = img.copy()
    pen = ImageDraw.Draw(out)
    for d in draws.values():
        x0, sx, y0, sy = d["cal"]
        ax_x, ax_y, right, top = d["panel"]
        xs = np.linspace(0, (right - x0) / sx, 200)
        ys = exponential(xs, *d["fit"])
        pts = [(x0 + sx * x, y0 + sy * v) for x, v in zip(xs, ys, strict=True)]
        pen.line([p for p in pts if top <= p[1] <= ax_y], fill=(255, 0, 0), width=1)
        for cx, cy in d["centres"]:
            pen.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), outline=(0, 90, 255))
        for v in LABELS:
            pen.line((x0 + sx * v, ax_y - 3, x0 + sx * v, ax_y + 3), fill=(0, 160, 0))
            pen.line((ax_x - 3, y0 + sy * v, ax_x + 3, y0 + sy * v), fill=(0, 160, 0))
    out.save(OVERLAY)


def main() -> int:
    img = Image.open(FIGURE).convert("RGB")
    im = np.asarray(img).astype(int)
    tables, draws = [], {}
    print(f"{'glomerulus':>10s}{'intercept':>10s}{'plateau':>9s}{'k':>8s}{'px on curve':>12s}"
          f"{'points':>7s}{'px/100 Hz x, y':>16s}")  # fmt: skip
    for name in PANELS:
        df, d = read(im, name)
        tables.append(df)
        draws[name] = d
        y0, a, k = d["fit"]
        _, sx, _, sy = d["cal"]
        print(f"{name:>10s}{y0 + a:10.1f}{y0:9.1f}{k:8.4f}{d['n']:12d}{len(d['centres']):7d}"
              f"{100 * sx:9.1f} {100 * sy:6.1f}")  # fmt: skip
    overlay(img, draws)
    table = pd.concat(tables, ignore_index=True)
    table.to_parquet(OUT, index=False)
    curve_rows = table[table.kind == "curve"]
    print(f"{len(curve_rows)} curve rows and {(table.kind == 'point').sum()} points over "
          f"{len(PANELS)} glomeruli -> {OUT}; check {OVERLAY}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
