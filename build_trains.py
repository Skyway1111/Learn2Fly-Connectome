"""Kazama and Wilson 2008 Fig 8D, 8G, 9C, 9D, S8B to S8D, and 2009 Fig 5a, 5c, S2a, digitized."""

# ruff: noqa: T201 - the printed table is the gate

from __future__ import annotations

import sys
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage, optimize, signal

import build_kazama

D = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/"
PAPERS = D + "papers/"
# Both supplements and the 2009 paper are vector art, from kazamalab.riken.jp/pdf/: a marker's
# centre and a whisker's ends are the PDF's own coordinates in points.
SUPP_2008 = PAPERS + "kazama-wilson-2008/supplement.pdf"
MAIN_2009 = PAPERS + "kazama-wilson-2009/main.pdf"
SUPP_2009 = PAPERS + "kazama-wilson-2009/supplement.pdf"
FIG8 = PAPERS + "kazama-wilson-2008/gr8_lrg.jpg"  # the publisher's 2,075 px Fig 8
FIG9 = PAPERS + "kazama-wilson-2008/gr9_lrg.jpg"
OUT = D + "kazama-2008/trains.parquet"
PAIRS = D + "kazama-2008/pairs.parquet"
OVERLAY = D + "kazama-2008/trains.png"
COLUMNS = ["panel", "glomerulus", "x", "value", "sem", "x_unit", "unit"]
# Marker panels: file, page, the clip in points, per axis two tick positions with their values
# (`calibrated` checks each against a drawn tick), the units, the glomerulus, the point count.
MARKER_PANELS = {
    "S8B recovery after 50 to 200 Hz": (
        SUPP_2008, 14, (380, 120, 515, 225), (386.70, 0.0, 443.30, 1000.0),
        (215.80, 0.0, 187.00, 1.0), "ms after the train", "pA", "VM2", 15),
    "S8D recovery after 7 Hz": (
        SUPP_2008, 14, (385, 455, 500, 580), (390.08, 0.0, 424.68, 10000.0),
        (567.38, 0.0, 518.78, 0.5), "ms of pause", "of the first", "VM2", 6),
    "S2a train 4 Hz": (
        SUPP_2009, 2, (80, 100, 230, 232), (86.93, 0.0, 132.08, 1000.0),
        (223.07, 0.0, 167.60, 0.5), "ms", "of the first", "DM4", 13),
}  # fmt: skip
MARKER_PT = (3.0, 5.0)  # a marker's box side in points
WHISKER_PT = (0.5, 60.0)  # a whisker sits this near its marker's centre and is shorter than this
TICK_PT = 0.3  # a calibration constant sits this near a drawn tick
STIMULUS_HZ = 7.0  # the conditioning rate, the time base of every 7 Hz panel
PULSE_MS = 3.0  # a pulse interval read off a panel sits this near its protocol's
# S8C, one cell's 7 Hz train before and after a pause: the trace's clip, its L bar's and values.
S8C = (SUPP_2008, 14, (80, 480, 305, 545), (255, 535, 300, 575), 4.0, 1000.0)
BAR_DRIFT = 0.1  # a hand-drawn time bar against the stimulus's own clock
# Fig 5a's dots and 5c's curve on the 2009 paper's page 4: the clip, the ticks' clip, the axes.
FIG5A = (MAIN_2009, 4, (330.0, 459.0, 397.5, 520.0), (325, 455, 400, 525),
         (330.85, 0.0, 371.14, 40.0), (519.43, 0.0, 482.70, 40.0))  # fmt: skip
FIG5C = (MAIN_2009, 4, (332.5, 555.0, 396.0, 608.0), (325, 545, 400, 615),
         (332.07, 0.0, 395.15, 500.0), (608.27, 0.0, 551.72, 0.10))  # fmt: skip
DOT_PT = 2.0  # a scatter dot's box side stays under this
OUTLINE = (0.3, 50)  # Fig 5c's curve: a fill darker than this with more vertices than this
BIN_MS = 5.0  # the outline's vertices land on this grid
FIG5A_R = (0.64, 0.02)  # the panel's printed r and the tolerance the dots must meet
ORN_HZ = 3.44  # Kazama 2009's DM4 ORN rate, which the interval distribution's mean must meet
# Fig 8D on the 2,075 px figure: the trace's box, the 2 pA bar's, the 7 Hz bar's rows and span.
FIG8D = ((250, 1120, 1700, 1375), (1540, 1300, 1565, 1365), 2.0, (1094, 1099), 4000.0, 28)
EVENT_PX = 12  # a trough stands this far under the trace around it
BASE_PX = (8, 3)  # an event's baseline: the trace's columns this far before its downstroke
STEADY = 14  # a 7 Hz train's steady state is read from this event on
# Fig 8G's box: the first pulse's dot sits at (1, 1) by definition, the origin at the axes' corner.
FIG8G = (1325, 1960, 1960, 2560)
LINE_SPAN = (0.02, 1.05)  # the grey regression line's extent in the panel's units
CLOUD_X = 0.9  # the cloud lies left of this, clear of the first pulse's dot
CLOUD_SPAN = (2, 98)  # the cloud's edges: these percentiles of its ink along the amplitude axis
# Fig 9C and 9D: the box per panel; the grey dots under the axis mark the seven frequencies.
FIG9_PANELS = {"9C charge 100 ms": (230, 850, 920, 1400),
               "9D charge 500 ms": (1230, 850, 1909, 1400)}  # fmt: skip
FIG9_HZ = (10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 200.0)
FIG9_UNIT_HZ = 100.0  # each panel is normalized to its own value here
ORIGIN_PX = 6  # the grey dots' 0 Hz sits this near the y axis
DOT_PX = 5  # an opening that keeps a filled marker and removes a whisker, a curve and an axis
RECOVERY_S = (7.5, 1.0)  # S8D's stated constant and the tolerance its refit must meet
# Fig 9B, four averaged currents by colour: the traces' box, the L bar's box with its 2 pA and
# 100 ms, and the boxes cut out, the bar with its labels and the legend. 50 Hz is the dark ink.
FIG9B = ((1140, 90, 1870, 650), (1415, 530, 1540, 635), 2.0, 100.0,
         ((1415, 520, 1600, 650), (1640, 430, 1909, 650)))  # fmt: skip
FIG9B_HZ = {20.0: "magenta", 50.0: "dark", 100.0: "blue", 200.0: "green"}
INKS = {  # an ink's red, green and blue bounds
    "magenta": ((151, 255), (0, 89), (81, 255)),
    "blue": ((0, 119), (0, 255), (151, 255)),
    "green": ((0, 119), (121, 255), (0, 119)),
    "dark": ((0, 69), (0, 69), (0, 69)),
}
ONSET = 0.1  # the stimulus starts where the 200 Hz trace first passes this share of its peak
# The traces' charge ratios are gated on Fig 9D alone, inside its 2 SEM. On Fig 9C they are
# printed: the panel averages each cell's ratio, the traces are averaged first, and 20 and 50 Hz
# read 0.10 and 0.12 over it. A tolerance wide enough to pass that would be fitted to the miss.
FIG9B_GATE = "9D charge 500 ms"


def drawings(path: str, page: int, clip: tuple) -> list[dict]:
    """The page's drawings that touch `clip`."""
    # a tick's rectangle has no area, and `Rect.intersects` is false for an empty rectangle
    x0, y0, x1, y1 = clip
    return [d for d in fitz.open(path)[page - 1].get_drawings()
            if d["rect"].x1 >= x0 and d["rect"].x0 <= x1 and d["rect"].y1 >= y0
            and d["rect"].y0 <= y1]  # fmt: skip


def calibrated(found: list[dict], x: tuple, y: tuple) -> tuple:
    """The two axes' maps from points to values, each tick constant checked against the page."""
    ticks = ([], [])
    for d in found:
        for item in d["items"]:
            if item[0] in ("l", "re"):
                a, b = (item[1], item[2]) if item[0] == "l" else (item[1].tl, item[1].br)
                ticks[0].append((a.x + b.x) / 2)
                ticks[1].append((a.y + b.y) / 2)
    for axis, (p0, _, p1, _) in enumerate((x, y)):
        for at in (p0, p1):
            near = float(np.abs(np.array(ticks[axis]) - at).min())
            if near > TICK_PT:
                msg = f"no tick within {TICK_PT} pt of {at}: the nearest is {near:.2f} away"
                raise ValueError(msg)
    return tuple(lambda pt, c=c: c[1] + (np.asarray(pt) - c[0]) * (c[3] - c[1]) / (c[2] - c[0])
                 for c in (x, y))  # fmt: skip


def marker_panel(name: str) -> pd.DataFrame:
    """Open circles with their whiskers: x, value and SEM in the panel's units."""
    path, page, clip, x, y, x_unit, unit, glomerulus, _ = MARKER_PANELS[name]
    found = drawings(path, page, clip)
    to_x, to_y = calibrated(found, x, y)
    box = fitz.Rect(clip)
    centres = [((d["rect"].x0 + d["rect"].x1) / 2, (d["rect"].y0 + d["rect"].y1) / 2)
               for d in found if {i[0] for i in d["items"]} == {"c"}
               and MARKER_PT[0] < d["rect"].width < MARKER_PT[1]
               and box.contains(d["rect"])]  # fmt: skip
    whiskers = [(i[1].x, abs(i[1].y - i[2].y)) for d in found for i in d["items"]
                if i[0] == "l" and i[1].x == i[2].x]  # fmt: skip
    per_unit = abs((y[2] - y[0]) / (y[3] - y[1]))
    rows = []
    for cx, cy in sorted(centres):
        # a whisker runs through its marker, SEM each way; a marker without one hides it
        spans = [h for wx, h in whiskers if abs(wx - cx) < WHISKER_PT[0] and 0 < h < WHISKER_PT[1]]
        rows.append((name, glomerulus, float(to_x(cx)), float(to_y(cy)),
                     max(spans, default=0.0) / 2 / per_unit, x_unit, unit))  # fmt: skip
    return pd.DataFrame(rows, columns=COLUMNS)


def events(at: np.ndarray, y: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray]:
    """The troughs of a trace whose rows grow downward, and each one's depth under its base."""
    troughs, _ = signal.find_peaks(y, prominence=px)
    depth = []
    for k in troughs:
        start = k  # the downstroke starts where the trace last ran flat
        while start > 0 and y[start - 1] < y[start]:
            start -= 1
        lo, hi = max(0, start - BASE_PX[0]), max(1, start - BASE_PX[1] + 1)
        depth.append(y[k] - np.median(y[lo:hi]))
    return at[troughs], np.array(depth)


def s8c() -> pd.DataFrame:
    """One VM2 cell's 7 Hz train from rest, a pause, then 7 Hz again, from the vector trace."""
    path, page, clip, bar, bar_pa, bar_ms = S8C
    trace = max(drawings(path, page, clip), key=lambda d: len(d["items"]))
    pts = np.array([(i[1].x, i[1].y) for i in trace["items"] if i[0] == "l"])
    corner = next(d for d in drawings(path, page, bar) if fitz.Rect(bar).contains(d["rect"]))
    # the polyline doubles back inside an event, so read the lowest point per 0.25 pt column
    cols = np.round((pts[:, 0] - pts[:, 0].min()) * 4).astype(int)
    low = pd.Series(pts[:, 1]).groupby(cols).max()
    at, depth = events(low.index.to_numpy() / 4, low.to_numpy(), EVENT_PX / 4)
    # time comes from the stimulus and the hand-drawn bar is the check (digitization.md)
    gaps = np.diff(at)
    per_ms = gaps[gaps < 2 * np.median(gaps)].mean() * STIMULUS_HZ / 1000  # the pause left out
    pa = depth / corner["rect"].height * bar_pa
    table = pd.DataFrame({"panel": "S8C train 7 Hz", "glomerulus": "VM2",
                          "x": (at - at[0]) / per_ms, "value": pa,
                          "sem": 0.0, "x_unit": "ms", "unit": "pA"})  # fmt: skip
    table.attrs["bar"] = corner["rect"].width / per_ms / bar_ms
    return table


def fig8d(pen: ImageDraw.ImageDraw) -> pd.DataFrame:
    """One VM2 cell's averaged trace: the 7 Hz train from rest, its events' depths in pA."""
    box, bar, bar_pa, bar_rows, bar_ms, _ = FIG8D
    dark, _ = build_kazama.masks(build_kazama.image(FIG8))
    x0, y0, x1, y1 = bar
    per_pa = dark[y0:y1, x0:x1].sum(0).max() / bar_pa  # a filled rectangle: no line caps
    x0, y0, x1, y1 = box
    ink = dark[y0:y1, x0:x1].copy()
    ink[:, bar[0] - 20 - x0 :] = False  # the bar and its label
    cols = np.flatnonzero(ink.any(0))
    bottom = np.array([np.flatnonzero(ink[:, c]).max() for c in cols]).astype(float)
    seven = np.flatnonzero(dark[bar_rows[0] : bar_rows[1], x0:x1].all(0))
    per_ms = (seven.max() - seven.min()) / bar_ms
    at, depth = events(cols.astype(float), bottom, EVENT_PX)
    keep = at <= seven.max()  # the 7 Hz bar's events; Fig 8F holds the 20 Hz train
    for col, d in zip(at[keep], depth[keep], strict=True):
        low = y0 + bottom[cols == col][0]
        pen.line([(x0 + col, low - d), (x0 + col, low)], fill=(255, 0, 0), width=2)
    return pd.DataFrame({"panel": "8D train 7 Hz", "glomerulus": "VM2",
                         "x": (at[keep] - at[0]) / per_ms, "value": depth[keep] / per_pa,
                         "sem": 0.0, "x_unit": "ms", "unit": "pA"})  # fmt: skip


def opened(mask: np.ndarray) -> np.ndarray:
    """`mask` less everything thinner than a marker: whiskers, curves, axes, text strokes."""
    return ndimage.binary_opening(mask, structure=np.ones((DOT_PX, DOT_PX), bool), iterations=2)


def filled(mask: np.ndarray) -> list[tuple[float, float]]:
    """The centres of the filled round markers that stand alone in `mask`."""
    labels, _ = ndimage.label(opened(mask))
    return [ndimage.center_of_mass(labels == k)[::-1]
            for k, (rows, cols) in enumerate(ndimage.find_objects(labels), 1)
            if max(rows.stop - rows.start, cols.stop - cols.start) < 6 * DOT_PX]  # fmt: skip


def fig9(name: str, pen: ImageDraw.ImageDraw) -> pd.DataFrame:
    """Charge against frequency over the value at 100 Hz: the grey dots give the frequencies."""
    x0, y0, x1, y1 = FIG9_PANELS[name]
    dark, grey = build_kazama.masks(build_kazama.image(FIG9))
    dark, grey = dark[y0:y1, x0:x1], grey[y0:y1, x0:x1]
    axis_row, axis_col = int(np.argmax(dark.sum(1))), int(np.argmax(dark.sum(0)))  # 0% and 0 Hz
    # the low frequencies' grey dots touch; the three highest stand alone and carry the calibration
    xs = sorted(cx for cx, cy in filled(grey) if cy > axis_row)[-3:]
    slope, origin = np.polyfit(FIG9_HZ[-3:], xs, 1)
    if abs(origin - axis_col) > ORIGIN_PX:
        msg = f"{name}: the grey dots put 0 Hz at {origin:.0f} px and the y axis is at {axis_col}"
        raise ValueError(msg)
    data = dark.copy()
    data[axis_row - 3 :] = False
    data[:, : axis_col + 4] = False
    core = opened(data)
    rows = []
    for f in FIG9_HZ:
        # 10, 15 and 20 Hz touch, so a blob is no marker: read each frequency's own column,
        # where a neighbour a marker's radius away has no chord
        cx = round(origin + slope * f)
        body = np.flatnonzero(core[:, cx - 1 : cx + 2].any(1))
        cy, height = (body.min() + body.max()) / 2, body.max() - body.min() + 1
        run = next(r for r in build_kazama.spans(data[:, cx]) if r[0] <= cy <= r[-1])
        rows.append((f, axis_row - cy, max(0.0, (len(run) - height) / 2)))
        pen.ellipse([x0 + cx - 3, y0 + cy - 3, x0 + cx + 3, y0 + cy + 3], outline=(255, 0, 0))
    table = pd.DataFrame(rows, columns=["x", "value", "sem"])
    full = float(table.value[table.x == FIG9_UNIT_HZ].iloc[0])
    # the unit row has no spread by definition; its whisker read is the marker's own edge
    sem = np.where(table.x == FIG9_UNIT_HZ, 0.0, table["sem"] / full)
    return table.assign(panel=name, glomerulus="VM2", value=table.value / full, sem=sem,
                        x_unit="Hz", unit="of the charge at 100 Hz")[COLUMNS]  # fmt: skip


def inks(im: np.ndarray) -> dict[str, np.ndarray]:
    """Fig 9B's four inks by INKS' channel bounds; the 50 Hz trace shares the dark ink."""
    return {name: np.all([(im[..., k] >= lo) & (im[..., k] <= hi)
                          for k, (lo, hi) in enumerate(bounds)], 0)
            for name, bounds in INKS.items()}  # fmt: skip


def fig9b(pen: ImageDraw.ImageDraw) -> pd.DataFrame:
    """The four averaged currents in pA, inward positive, against ms from the stimulus's start."""
    box, bar_box, bar_pa, bar_ms, cuts = FIG9B
    im = build_kazama.image(FIG9)
    ink = inks(im)
    px_v, px_h, _, _ = build_kazama.scale_bar(ink["dark"], bar_box)
    traces = {}
    for hz, colour in FIG9B_HZ.items():
        xs, ys = build_kazama.trace(ink[colour], box, list(cuts), "mean")
        head = max(3, round(xs.size * build_kazama.HEAD))
        traces[hz] = xs, (ys - ys[:head].mean()) * bar_pa / px_v, ys  # down is inward
    xs, pa, _ = traces[max(traces)]
    x_on = xs[np.argmax(pa > ONSET * pa.max())]
    rows = []
    for hz, (xs, pa, ys) in traces.items():
        # a trace hidden under another has no ink in those columns: the grid interpolates them
        grid = np.arange(xs[0], xs[-1] + 1)
        value = np.interp(grid, xs, pa)
        rows.append(pd.DataFrame({"panel": f"9B current {hz:.0f} Hz", "glomerulus": "VM2",
                                  "x": (grid - x_on) * bar_ms / px_h, "value": value, "sem": 0.0,
                                  "x_unit": "ms", "unit": "pA"}))  # fmt: skip
        pen.point(list(zip(xs.tolist(), (ys - 2).tolist(), strict=True)), fill=(255, 0, 0))
    return pd.concat(rows, ignore_index=True)


def charge_ratios(traces: pd.DataFrame, ms: float) -> dict[float, float]:
    """Each Fig 9B trace's charge in its first `ms` over the 100 Hz trace's, Fig 9C's read."""
    total = {}
    for name, t in traces.groupby("panel"):
        inside = t[(t.x >= 0) & (t.x < ms)]
        total[float(name.split()[2])] = float(np.trapezoid(inside.value, inside.x))
    return {hz: q / total[FIG9_UNIT_HZ] for hz, q in total.items()}


def fig8g(pen: ImageDraw.ImageDraw) -> pd.DataFrame:
    """The grey regression line of the CV-squared ratio on the amplitude ratio, and the cloud."""
    x0, y0, x1, y1 = FIG8G
    dark, grey = build_kazama.masks(build_kazama.image(FIG8))
    dark, grey = dark[y0:y1, x0:x1], grey[y0:y1, x0:x1]
    row0, col0 = int(np.argmax(dark.sum(1))), int(np.argmax(dark.sum(0)))  # the axes
    one = max(m for m in filled(dark) if m[0] > col0 + DOT_PX and m[1] < row0 - DOT_PX)
    to_x = lambda c: (c - col0) / (one[0] - col0)  # noqa: E731 - the panel's x axis
    to_y = lambda r: (row0 - r) / (row0 - one[1])  # noqa: E731 - the panel's y axis
    rows, cols = np.nonzero(grey)
    line = (to_x(cols) > LINE_SPAN[0]) & (to_x(cols) < LINE_SPAN[1]) & (to_y(rows) > LINE_SPAN[0])
    slope, intercept = np.polyfit(to_x(cols[line]), to_y(rows[line]), 1)
    # the dots overlap, so the cloud is read as ink: a centroid, never a count (digitization.md)
    cloud = opened(dark)
    cloud[:, : col0 + DOT_PX], cloud[row0 - DOT_PX :] = False, False
    cr, cc = np.nonzero(cloud & (to_x(np.arange(dark.shape[1]))[None, :] < CLOUD_X))
    ends = [
        (x0 + col0, y0 + row0 - intercept * (row0 - one[1])),
        (x0 + one[0], y0 + row0 - (intercept + slope) * (row0 - one[1])),
    ]
    pen.line(ends, fill=(255, 0, 0))
    return pd.DataFrame({
        "panel": "8G CV squared ratio on amplitude ratio", "glomerulus": "VM2",
        "x": [0.0, 1.0, float(to_x(cc).mean()), *np.percentile(to_x(cc), CLOUD_SPAN)],
        "value": [intercept, intercept + slope, float(to_y(cr).mean()), np.nan, np.nan],
        "sem": 0.0, "unit": "ratio",
        "x_unit": ["line at 0", "line at 1", "the cloud's ink centroid", "the cloud's left edge",
                   "the cloud's right edge"]})  # fmt: skip


def fig5a() -> pd.DataFrame:
    """Paired spontaneous EPSC amplitudes in two DM4 PNs, one dot per synchronous pair."""
    path, page, clip, axes, x, y = FIG5A
    to_x, to_y = calibrated(drawings(path, page, axes), x, y)
    box = fitz.Rect(clip)
    dots = np.array([((d["rect"].x0 + d["rect"].x1) / 2, (d["rect"].y0 + d["rect"].y1) / 2)
                     for d in drawings(path, page, clip)
                     if max(d["rect"].width, d["rect"].height) < DOT_PT
                     and {i[0] for i in d["items"]} == {"c"}
                     and box.contains(d["rect"])])  # fmt: skip
    return pd.DataFrame({"epsc1_pa": to_x(dots[:, 0]), "epsc2_pa": to_y(dots[:, 1])})


def interval_tail(curve: pd.DataFrame, hz: float) -> tuple[float, float]:
    """The share and mean ms past the axis of an exponential tail that meets the rate `hz`."""
    # Fig 5c's bins sum to 1 inside 500 ms, which alone would be a 6.1 Hz ORN. The tail continues
    # the last bins' density, and its share is what brings the mean interval to 1 / hz.
    inside = float((curve.x * curve.value).sum() / curve.value.sum())
    density = float(curve.value.iloc[-5:].mean() / curve.value.sum() / np.diff(curve.x).mean())
    past = lambda m: m / ((1 - m) * density)  # noqa: E731 - the tail's mean, by continuity

    def gap(m: float) -> float:
        """The mean interval at tail share `m`, less the one the rate needs."""
        return (1 - m) * inside + m * (curve.x.max() + past(m)) - 1000 / hz

    share = optimize.brentq(gap, 1e-6, 1 - 1e-6)
    return float(share), float(past(share))


def fig5c() -> pd.DataFrame:
    """The DM4 ORNs' interspike-interval histogram: the black outline's centre per vertex column."""
    path, page, clip, axes, x, y = FIG5C
    to_x, to_y = calibrated(drawings(path, page, axes), x, y)
    black = next(d for d in drawings(path, page, clip) if d.get("fill")
                 and max(d["fill"]) < OUTLINE[0] and len(d["items"]) > OUTLINE[1])  # fmt: skip
    pts = np.array([(i[1].x, i[1].y) for i in black["items"] if i[0] == "l"])
    # the outline runs out along one edge of the stroke and back along the other
    edges = pd.DataFrame({"t": np.round(to_x(pts[:, 0]) / BIN_MS) * BIN_MS, "p": to_y(pts[:, 1])})
    curve = edges.groupby("t").p.mean().clip(lower=0).reset_index()
    curve = pd.DataFrame(
        {
            "panel": "5c interspike interval",
            "glomerulus": "DM4",
            "x": curve.t,
            "value": curve.p,
            "sem": 0.0,
            "x_unit": "ms",
            "unit": "probability",
        }
    )
    share, past = interval_tail(curve, ORN_HZ)
    tail = pd.DataFrame(
        {
            "panel": "5c interval tail",
            "glomerulus": "DM4",
            "x": curve.x.max(),
            "value": [share, past],
            "sem": 0.0,
            "x_unit": "ms, the axis's end",
            "unit": ["share", "mean ms past the end"],
        }
    )
    return pd.concat([curve, tail], ignore_index=True)


def steady(train: pd.DataFrame) -> float:
    """A 7 Hz train's steady state over its first event, read before any pause."""
    first = train[train.x < FIG8D[4] + 1000 / STIMULUS_HZ]
    return float(first.value.iloc[STEADY:].mean() / train.value.iloc[0])


def main() -> int:
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    sheet, sheet9 = Image.open(FIG8).convert("RGB"), Image.open(FIG9).convert("RGB")
    trace = s8c()
    tables = [marker_panel(name) for name in MARKER_PANELS]
    tables += [trace, fig8d(ImageDraw.Draw(sheet)), fig8g(ImageDraw.Draw(sheet)), fig5c()]
    tables += [fig9(name, ImageDraw.Draw(sheet9)) for name in FIG9_PANELS]
    currents = fig9b(ImageDraw.Draw(sheet9))
    table = pd.concat([*tables, currents], ignore_index=True)
    pairs = fig5a()
    table.to_parquet(OUT, index=False)
    pairs.to_parquet(PAIRS, index=False)
    both = Image.new("RGB", (sheet.width + sheet9.width, sheet.height), "white")
    both.paste(sheet, (0, 0))
    both.paste(sheet9, (sheet.width, 0))
    both.save(OVERLAY)
    print(table[~table.panel.str.startswith("9B")].round(3).to_string(index=False))
    at = dict(tuple(table.groupby("panel")))
    ok = all(len(at[name]) == panel[-1] for name, panel in MARKER_PANELS.items())
    d = at["S8D recovery after 7 Hz"]
    fit, _ = optimize.curve_fit(lambda s, a, tau: 1 - a * np.exp(-s / tau), d.x / 1000, d.value,
                                p0=(0.5, 5.0))  # fmt: skip
    ok &= abs(fit[1] - RECOVERY_S[0]) <= RECOVERY_S[1]
    print(
        f"  S8D: {len(d)} points, 1 - {fit[0]:.3f} exp(-t / {fit[1]:.2f} s) against the stated "
        f"{RECOVERY_S[0]} s; the 7 Hz steady state {1 - fit[0]:.3f} of the first event"
    )
    b = at["S8B recovery after 50 to 200 Hz"]
    fit_b, _ = optimize.curve_fit(lambda s, a, tau: a * (1 - np.exp(-s / tau)), b.x / 1000,
                                  b.value, p0=(2.5, 0.4))  # fmt: skip
    ok &= abs(np.diff(b.x).mean() - 1000 / STIMULUS_HZ) < PULSE_MS
    print(
        f"  S8B: {len(b)} points every {np.diff(b.x).mean():.1f} ms, the 7 Hz test pulses; "
        f"{fit_b[0]:.2f} pA (1 - exp(-t / {fit_b[1] * 1000:.0f} ms))"
    )
    s2 = at["S2a train 4 Hz"]
    ok &= abs(np.diff(s2.x).mean() - 1000 / build_kazama.operating.RESTING_HZ) < PULSE_MS
    print(
        f"  Supplementary Fig 2a: {len(s2)} points every {np.diff(s2.x).mean():.1f} ms, the "
        f"first {s2.value.iloc[0]:.3f}, the last three {s2.value.iloc[-3:].mean():.3f}"
    )
    eight = at["8D train 7 Hz"]
    ok &= len(eight) == FIG8D[5]
    ok &= abs(np.median(np.diff(eight.x)) - 1000 / STIMULUS_HZ) < PULSE_MS
    ok &= abs(trace.attrs["bar"] - 1) < BAR_DRIFT
    for name, train in (("Fig 8D", eight), ("S8C", at["S8C train 7 Hz"])):
        print(
            f"  {name}: {len(train)} events, the first {train.value.iloc[0]:.2f} pA, from event "
            f"{STEADY + 1} on {steady(train):.3f} of it"
        )
    print(
        f"  S8C: its 1 s bar reads {trace.attrs['bar']:.3f} s on the 7 Hz clock; the pause "
        f"{np.diff(at['S8C train 7 Hz'].x).max():.0f} ms"
    )
    r = float(np.corrcoef(pairs.epsc1_pa, pairs.epsc2_pa)[0, 1])
    ok &= abs(r - FIG5A_R[0]) <= FIG5A_R[1]
    print(
        f"  Fig 5a: {len(pairs)} pairs, r {r:.3f} against the printed {FIG5A_R[0]}; amplitudes "
        f"{pairs.epsc1_pa.mean():.1f} +- {pairs.epsc1_pa.std():.1f} and "
        f"{pairs.epsc2_pa.mean():.1f} +- {pairs.epsc2_pa.std():.1f} pA"
    )
    c, tail = at["5c interspike interval"], at["5c interval tail"].value.to_numpy()
    inside = float((c.x * c.value).sum() / c.value.sum())
    print(
        f"  Fig 5c: {len(c)} bins sum to {c.value.sum():.3f}, the mode "
        f"{c.x[c.value.idxmax()]:.0f} ms, the mean inside {inside:.0f} ms; {ORN_HZ} Hz puts "
        f"{tail[0]:.3f} of the intervals past the axis, {tail[1]:.0f} ms past it in the mean"
    )
    g = at["8G CV squared ratio on amplitude ratio"]
    print(
        f"  Fig 8G: the grey line runs {g.value.iloc[0]:.3f} to {g.value.iloc[1]:.3f}, slope "
        f"{g.value.iloc[1] - g.value.iloc[0]:.3f}; the cloud's ink centres on amplitude ratio "
        f"{g.x.iloc[2]:.3f}, CV-squared ratio {g.value.iloc[2]:.3f}, and spans "
        f"{g.x.iloc[3]:.3f} to {g.x.iloc[4]:.3f}"
    )
    ok &= check_fig9(at, currents)
    print(f"-> {OUT}, {PAIRS}; check {OVERLAY}: {'ok' if ok else 'DRIFT'}")
    return 0 if ok else 1


def check_fig9(at: dict[str, pd.DataFrame], currents: pd.DataFrame) -> bool:
    """Fig 9C and 9D's seven points each, and Fig 9B's traces' charges on those panels."""
    ok = True
    for name in FIG9_PANELS:
        t = at[name]
        ok &= len(t) == len(FIG9_HZ)
        print(f"  Fig {name}: " + ", ".join(f"{q.x:.0f} Hz {q.value:.2f} +- {q.sem:.2f}"
                                           for q in t.itertuples()))  # fmt: skip
        # Fig 9B's traces are the same four cells' means, so their charges must land on the panel
        ratios = charge_ratios(currents, float(name.split()[2]))
        point = t.set_index("x")
        inside = all(abs(q - point.value[hz]) <= 2 * point["sem"][hz] for hz, q in ratios.items())
        ok &= inside or name != FIG9B_GATE
        print("    Fig 9B's traces over the same window: "
              + ", ".join(f"{hz:.0f} Hz {q:.2f}" for hz, q in ratios.items())
              + f": {'inside' if inside else 'outside'} 2 SEM"
              + ("" if name == FIG9B_GATE else ", printed and not gated"))  # fmt: skip
    peaks = currents.groupby("panel").value.max()
    print("  Fig 9B: " + ", ".join(f"{k.split()[2]} Hz peaks {v:.2f} pA" for k, v in peaks.items())
          + f"; {len(currents) // len(peaks)} columns a trace")  # fmt: skip
    return bool(ok)


if __name__ == "__main__":
    sys.exit(main())
