"""Kazama and Wilson 2008 Fig 2A, 2C, 4A, 4B, 8C, 8F, S2 and Gouwens 2009 Fig 1C, 7A, 7C."""

# ruff: noqa: T201 - the printed table is the gate
# file-length-ok: one reader per panel kind over one overlay and one table of targets

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

from learn2fly import DATA
from learn2fly.olfaction import kazama, operating

D = f"{DATA}/"
PAPERS = D + "papers/"
FIG2 = PAPERS + "kazama-wilson-2008/nihms50686f2.jpg"
FIG4 = PAPERS + "kazama-wilson-2008/nihms50686f4.jpg"
FIG_S2 = PAPERS + "kazama-wilson-2008/supp_S2.png"  # page 7 of the supplement at 150 dpi
FIG7 = PAPERS + "gouwens-wilson-2009/zns9990964740007.jpg"
OUT = D + "kazama-2008/resting.parquet"
TRACES = D + "kazama-2008/traces.parquet"
RASTER = D + "kazama-2008/raster.parquet"
OVERLAY = D + "kazama-2008/digitized.png"
INK = 110  # every channel under this is the trace, the axis or a bar
GREY = (120, 200, 25)  # Fig 2A's uEPSP: the mean inside, the channel spread under
COLOUR = 40  # a bar's fill: some channel pair this far apart
MIN_BAR_PX = 200
LINE_PX = 2  # a scale bar's run includes the other bar's width (TRAPS.md)
HEAD = 0.03  # the trace's first columns are its baseline, before the artifact or any event
# Trace panels: the trace's box, the L-shaped scale bar's box and values, the ink's colour, the
# column read (mean row, or bottom row past spikes), the label boxes cut out (`read_trace`).
TRACE_PANELS = {
    # Fig 2A's one vertical bar reads 5 pA for the black trace and 2 mV for the grey one
    "2A uEPSC": (FIG2, (0, 0, 340, 300), (250, 240, 320, 295), {"pA": 5.0, "ms": 50.0}, "dark",
                 "mean", [(0, 0, 60, 60), (140, 185, 235, 212)]),
    "2A uEPSP": (FIG2, (0, 0, 340, 300), (250, 240, 320, 295), {"mV": 2.0, "ms": 50.0}, "grey",
                 "mean", [(0, 0, 60, 60), (140, 80, 235, 108), (140, 185, 235, 212),
                          (260, 210, 340, 240)]),
    "2C spontaneous": (FIG2, (40, 380, 320, 625), (400, 520, 470, 590), {"pA": 10.0, "ms": 50.0},
                       "dark", "mean", []),
    "2C evoked": (FIG2, (340, 380, 480, 520), (400, 520, 470, 590), {"pA": 10.0, "ms": 50.0},
                  "dark", "mean", []),
    "7A whole-cell": (FIG7, (0, 130, 340, 300), (225, 270, 290, 310), {"mV": 5.0, "ms": 250.0},
                      "dark", "bottom", [(20, 150, 115, 175), (225, 255, 340, 310)]),
}  # fmt: skip
# Bar panels: the box, the y axis's tick values top to bottom, the unit and the n per bar.
BAR_PANELS = {
    "4A uEPSC": (FIG4, (100, 40, 400, 420), (40.0, 20.0, 0.0), "pA", (9, 10, 9, 10)),
    "4B uEPSP": (FIG4, (440, 40, 800, 420), (5.0, 0.0), "mV", (7, 5, 5, 6)),
    "S2 input resistance": (FIG_S2, (430, 150, 760, 460), (1000.0, 500.0, 0.0), "MOhm",
                            (9, 10, 9, 10)),
}  # fmt: skip
# Marker panels, Fig 8F's uEPSC over the test train as a percentage of the first: the y and x
# ticks, and per curve its hollow marker's kind, its pulse interval and count (`markers`).
FIG8F = PAPERS + "kazama-wilson-2008/crop_8F.png"  # Fig 8's panel F at 3x (crop_panels.py)
MARKER_PANELS = {
    "8F train": (FIG8F, (100.0, 50.0, 0.0), (0.0, 250.0, 500.0),
                 {"15 Hz": ("circle", 1000 / 15, 8), "20 Hz": ("square", 50.0, 10),
                  "50 Hz": ("triangle", 20.0, 25)}, 6),
}  # fmt: skip
# A marker's interior names it: a triangle's centroid sits under its box's centre by this share
# of its height, a square fills its box above this share, a circle is the rest.
TRIANGLE_OFFSET, SQUARE_FILL = 0.04, 0.85
HOLE_PX = (60, 600)  # a marker's interior at 3x
LEGEND = (540, 250)  # right of and above: the legend's markers, left out
CLOSE_PX = 3  # a closing that mends a marker's outline where a curve crosses it
MARKER_INK = 128  # the 3x crop's anti-aliased outlines are lighter than the figures' ink
# Column panels, Gouwens Fig 7C's twelve f-V curves read where they cross a potential: the y
# and x ticks, the potentials read (`columns`); the overlapping rest points stay the text's.
FIG7C = PAPERS + "gouwens-wilson-2009/crop_7C.png"  # Fig 7's panel C at 3x (crop_panels.py)
COLUMN_PANELS = {  # the 0 tick lies on the x axis; the x ticks run every 10 mV from -90
    "7C rate": (FIG7C, (40.0, 30.0, 20.0, 10.0), tuple(range(-90, -20, 10)),
                (-65.0, -60.0, -55.0, -50.0, -45.0, -40.0)),
}  # fmt: skip
# Gouwens Fig 1C, one PN's spontaneous activity under three holds: the traces' columns, the y
# axis's ends in mV, and per holding current in pA its ink's channel bounds. His frame, corrected.
FIG1 = PAPERS + "gouwens-wilson-2009/zns9990964740001.jpg"
HOLD_ROWS = 320  # the traces lie above this row; the 500 ms bar and its label lie below it
HOLD_PANEL = (FIG1, (328, 552), (-30.0, -90.0),  # the columns end before the `I hold` labels
              {0.0: ((0, 0, 0), (89, 89, 89)), -20.0: ((171, 0, 91), (255, 109, 255)),
               -40.0: ((0, 81, 151), (109, 255, 255))})  # fmt: skip
SPIKE_MV = 8.0  # a column whose ink stands taller than this holds a spike
CROSSINGS = 4  # curves a column must cross for its read to count; four start below -65 mV
# Raster panels on the publisher's 2,075 px Fig 8: the time axis's rows and ticks in ms, then
# the panel's rows (`raster`). 8C is one PN at one unstated current; 8B is the reader's control.
FIG8 = PAPERS + "kazama-wilson-2008/gr8_lrg.jpg"
FIG8_AXIS = ((890, 930), (-250.0, 0.0, 250.0, 500.0, 750.0, 1000.0))
RASTER_PANELS = {
    "current step": (FIG8, FIG8_AXIS, (770, 895)),
    "odour": (FIG8, FIG8_AXIS, (630, 760)),
}
RASTER_TRIALS = 5
EDGE_ISIS = 10  # a trial's initial and final rates: its first and last this many intervals
FIRST_ISIS = 3  # the intervals a first-spike latency is read over: no current value enters
# The text's checks: the step fires above 100 spikes/s and does not decline, 104.2% of its
# start over 8 cells where this is one, and the odour response declines under the same read.
STEP_HZ, STEP_RATIO, ODOUR_RATIO = 100.0, 1.042, 0.5
# The paper's text, the calibration the reads must reproduce: the uEPSP over the 23 cells of
# Fig 4B, DM4's spontaneous and 4 Hz evoked EPSC (n 3), the uEPSC at 0.033 Hz (n 45), Fig S3.
TEXT = {
    "uEPSP text": (6.19, 0.45, 23), "uEPSC text": (29.0, 2.6, 45),
    "spontaneous EPSC": (10.6, 1.2, 3), "evoked 4 Hz EPSC": (10.7, 2.6, 3),
    "mEPSC": (kazama.MEPSC_PA, 0.04, 18),
}  # fmt: skip
TOLERANCE = {"uEPSP text": 0.4, "spontaneous EPSC": 2.4, "evoked 4 Hz EPSC": 5.2}
# Fig 8F's checks: the 20 Hz tenth against the earlier by-eye read within its bar, the 50 Hz
# curve's last five points at zero (the text: strong depression above 50 spikes/s).
TRAIN_TOLERANCE, TRAIN_TAIL = 0.1, 10.0
# Fig 2A's VM2 traces against Fig 4A and 4B's VM2 bars, two reads of one cell type: within 2 SEM.
TRACE_VS_BAR = (("uEPSC peak", "uEPSC"), ("uEPSP peak", "uEPSP"))


def image(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(int)


def masks(im: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The dark ink and the grey ink clear of the dark ink's anti-aliased halo."""
    dark = (im < INK).all(-1)
    mean, spread = im.mean(-1), im.max(-1) - im.min(-1)
    grey = (mean > GREY[0]) & (mean < GREY[1]) & (spread < GREY[2])
    return dark, grey & ~ndimage.binary_dilation(dark, iterations=2)


def scale_bar(dark: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float, int, int]:
    """Px per vertical unit and per horizontal unit of the L in `box`, less the line width."""
    x0, y0, x1, y1 = box
    region = dark[y0:y1, x0:x1]
    tall, wide = region.sum(0), region.sum(1)
    return (float(tall.max() - LINE_PX), float(wide.max() - LINE_PX),
            x0 + int(np.argmax(tall)), y0 + int(np.argmax(wide)))  # fmt: skip


def trace(
    mask: np.ndarray, box: tuple, cut: list[tuple], read: str
) -> tuple[np.ndarray, np.ndarray]:
    """Per column of the box's ink outside `cut`, the ink rows' mean or bottom: x and y."""
    ink = mask.copy()
    for x0, y0, x1, y1 in cut:
        ink[y0:y1, x0:x1] = False
    x0, y0, x1, y1 = box
    ink = ink[y0:y1, x0:x1]
    cols = np.flatnonzero(ink.any(0))
    rows = np.arange(ink.shape[0])
    at = np.mean if read == "mean" else np.max
    ys = np.array([at(rows[ink[:, x]]) for x in cols], float)
    return cols + x0, ys + y0


def read_trace(name: str) -> tuple[pd.DataFrame, dict]:
    """One trace panel onto kazama.SAMPLE_MS: t_ms from its first column, value from its bar."""
    path, box, bar_box, units, colour, read, cut = TRACE_PANELS[name]
    dark, grey = masks(image(path))
    px_v, px_h, bar_x, bar_y = scale_bar(dark, bar_box)
    (unit, per_unit), ms = next((k, v) for k, v in units.items() if k != "ms"), units["ms"]
    xs, ys = trace(dark if colour == "dark" else grey, box, [*cut, bar_box], read)
    t = (xs - xs[0]) * ms / px_h
    head = max(3, round(xs.size * HEAD))
    value = (ys[:head].mean() - ys) * per_unit / px_v  # up is positive
    grid = np.arange(0, t[-1], kazama.SAMPLE_MS)
    df = pd.DataFrame({"panel": name, "t_ms": grid, "value": np.interp(grid, t, value),
                       "unit": unit})  # fmt: skip
    draw = {"path": path, "xs": xs, "ys": ys, "bar": (bar_x, bar_y, px_v, px_h)}
    return df, draw


def bars(name: str) -> tuple[pd.DataFrame, dict]:
    """A bar panel: per bar its height and whisker in the axis's unit, from the y ticks."""
    path, box, ticks, unit, n = BAR_PANELS[name]
    im = image(path)
    x0, y0, x1, y1 = box
    region = (im[y0:y1, x0:x1] < INK).all(-1)
    axis_x = int(np.argmax(region.sum(0)))  # the y axis is the tallest dark column
    on = np.flatnonzero(region[:, axis_x])
    tick_rows = np.flatnonzero(region[: on[-1] + 1, axis_x - 4 : axis_x - 1].all(1))
    runs = np.split(tick_rows, np.flatnonzero(np.diff(tick_rows) > 1) + 1)
    found = np.array([float(run.mean()) for run in runs if run.size])
    if found.size != len(ticks):
        msg = f"{name}: {found.size} ticks found, {len(ticks)} expected: {found}"
        raise ValueError(msg)
    slope, intercept = np.polyfit(found, ticks, 1)
    value = lambda y: slope * y + intercept  # noqa: E731 - the calibration
    r, g, b = (im[y0:y1, x0:x1, k] for k in range(3))
    fill = (np.abs(r - g) > COLOUR) | (np.abs(g - b) > COLOUR) | (np.abs(r - b) > COLOUR)
    fill[:, : axis_x + 3] = False
    labels, count = ndimage.label(fill, np.ones((3, 3)))
    rows = []
    for k in range(1, count + 1):
        ys, xs = np.nonzero(labels == k)
        if xs.size < MIN_BAR_PX:
            continue
        centre = int(np.median(xs))
        whisker = np.flatnonzero(region[: ys.min(), centre])
        top = whisker.min() if whisker.size else ys.min()
        sem = value(top) - value(ys.min()) if whisker.size else np.nan
        rows.append((xs.min(), value(ys.min()), sem, ys.min() + y0, centre + x0, top + y0))
    rows.sort()
    if len(rows) != len(kazama.GLOMERULI):
        msg = f"{name}: {len(rows)} bars found: {[r[1] for r in rows]}"
        raise ValueError(msg)
    figure, observable = name.split(" ", 1)
    df = pd.DataFrame({
        "observable": observable, "glomerulus": kazama.GLOMERULI,
        "value": [r[1] for r in rows], "sem": [r[2] for r in rows], "n": n, "unit": unit,
        "source": f"Kazama and Wilson 2008 Fig {figure}",
    })  # fmt: skip
    draw = {"path": path, "bars": [(r[4], r[3], r[5]) for r in rows],
            "axis": (x0 + axis_x, found + y0)}  # fmt: skip
    return df, draw


def spans(on: np.ndarray) -> list[np.ndarray]:
    """The runs of consecutive set indices along `on`."""
    at = np.flatnonzero(on)
    return [r for r in np.split(at, np.flatnonzero(np.diff(at) > 1) + 1) if r.size]


def runs(on: np.ndarray) -> list[float]:
    """The centres of `spans`: a tick mark's, a curve's crossing."""
    return [float(r.mean()) for r in spans(on)]


def hollow_markers(dark: np.ndarray, axes: tuple[int, int]) -> list[tuple]:
    """Each hollow marker inside the axes: its kind, centre and the rows of its interior."""
    ax_x, ax_y = axes
    labels, count = ndimage.label(ndimage.binary_fill_holes(dark) & ~dark)
    out = []
    for k in range(1, count + 1):
        ys, xs = np.nonzero(labels == k)
        cx, cy = xs.mean(), ys.mean()
        if not HOLE_PX[0] < xs.size < HOLE_PX[1] or xs.min() < ax_x or ys.max() > ax_y:
            continue
        if cx > LEGEND[0] and cy < LEGEND[1]:
            continue
        height = np.ptp(ys) + 1
        if (cy - (ys.min() + ys.max()) / 2) / height > TRIANGLE_OFFSET:
            kind = "triangle"
        else:
            kind = "square" if xs.size / ((np.ptp(xs) + 1) * height) > SQUARE_FILL else "circle"
        out.append((kind, cx, cy, ys))
    return out


def markers(name: str) -> tuple[pd.DataFrame, dict]:
    """A marker panel: per curve and pulse its value and whisker, from the markers' interiors."""
    path, ticks_y, ticks_x, curves, n = MARKER_PANELS[name]
    grey = np.asarray(Image.open(path).convert("L")).astype(float)
    dark = ndimage.binary_closing(grey < MARKER_INK, np.ones((CLOSE_PX, CLOSE_PX)))
    ax_x, ax_y = int(np.argmax(dark.sum(0))), int(np.argmax(dark.sum(1)))
    to_y = np.polyfit(runs(dark[:ax_y, ax_x - 12 : ax_x - 2].all(1)), ticks_y, 1)
    to_x = np.polyfit(np.array(runs(dark[ax_y + 2 : ax_y + 12, ax_x:].all(0))) + ax_x, ticks_x, 1)
    found: dict[str, list] = {kind: [] for kind in ("square", "circle", "triangle")}
    for kind, cx, cy, ys in hollow_markers(dark, (ax_x, ax_y)):
        col = dark[:, round(cx)]
        up, down = int(ys.min()) - 1, int(ys.max()) + 1
        while up > 0 and col[up - 1]:  # the outline, then the whisker above it
            up -= 1
        while down < col.size - 1 and col[down + 1]:
            down += 1
        value = np.polyval(to_y, cy)
        above = np.polyval(to_y, up) - np.polyval(to_y, ys.min())  # past the outline's top
        below = np.polyval(to_y, ys.max()) - np.polyval(to_y, down)
        found[kind].append((np.polyval(to_x, cx), value, (above + below) / 2, cx, cy, up, down))
    rows, draw = [], []
    glomerulus = operating.TRAIN_GLOMERULUS
    for curve, (kind, interval, pulses) in curves.items():
        rows.append((f"train {curve}", glomerulus, 0.0, 100.0, 0.0, n, "%"))  # every curve's first
        for k in range(1, pulses):
            t = k * interval
            near = [m for m in found[kind] if abs(m[0] - t) < interval / 3]
            if len(near) != 1:  # every marker but the overlapping first must be found once
                msg = f"{name}: {len(near)} {kind} markers near {t:.0f} ms on {curve}"
                raise ValueError(msg)
            _, value, sem, *pen = near[0]
            rows.append((f"train {curve}", glomerulus, t, value, sem, n, "%"))
            draw.append(pen)
    df = pd.DataFrame(rows, columns=["observable", "glomerulus", "t_ms", "value", "sem", "n",
                                     "unit"])  # fmt: skip
    df["source"] = f"Kazama and Wilson 2008 Fig {name.split(maxsplit=1)[0]}"
    return df, {"path": path, "markers": draw}


def columns(name: str) -> tuple[pd.DataFrame, dict]:
    """A column panel: the curves' crossings at each potential, their mean, SEM and count."""
    path, ticks_y, ticks_x, at_mv = COLUMN_PANELS[name]
    dark = np.asarray(Image.open(path).convert("L")).astype(float) < MARKER_INK
    ax_x, ax_y = int(np.argmax(dark.sum(0))), int(np.argmax(dark.sum(1)))
    to_y = np.polyfit(runs(dark[:ax_y, ax_x - 12 : ax_x - 2].all(1)), ticks_y, 1)
    to_x = np.polyfit(np.array(runs(dark[ax_y + 2 : ax_y + 12, ax_x:].all(0))) + ax_x, ticks_x, 1)
    rows, draw = [], []
    source = f"Gouwens and Wilson 2009 Fig {name.split(maxsplit=1)[0]}"
    for mv in at_mv:  # one crossing per curve, the overlapping ones merged
        px = round((mv - to_x[1]) / to_x[0])
        crossings = [np.polyval(to_y, r) for r in runs(dark[: ax_y - 2, px - 1 : px + 2].any(1))]
        rows.append(
            (
                "rate at potential",
                "",
                mv,
                np.mean(crossings),
                np.std(crossings) / np.sqrt(len(crossings)),
                len(crossings),
                "Hz",
            )
        )
        draw.append((px, [(r - to_y[1]) / to_y[0] for r in crossings]))
    df = pd.DataFrame(rows, columns=["observable", "glomerulus", "v_mv", "value", "sem", "n",
                                     "unit"])  # fmt: skip
    df["source"] = source
    return df, {"path": path, "columns": draw}


def raster(name: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """A raster panel: every trial's spike times in ms, then the rows its trials give."""
    path, ((axis_y0, axis_y1), ticks_ms), (y0, y1) = RASTER_PANELS[name]
    dark = np.asarray(Image.open(path).convert("L")).astype(int) < INK
    axis = axis_y0 + int(np.argmax(dark[axis_y0:axis_y1].sum(1)))
    below = dark[axis + 6 : axis + 14].all(0)  # the tick marks hang under the axis line
    to_ms = np.polyfit(runs(below), ticks_ms, 1)
    x0, x1 = (round(r.mean()) for r in (spans(below)[0], spans(below)[-1]))
    trials = spans(dark[y0:y1, x0:x1].any(1))
    if len(trials) != RASTER_TRIALS:
        msg = f"{name}: {len(trials)} trials found, {RASTER_TRIALS} expected"
        raise ValueError(msg)
    times, draw, stats, isis = [], [], [], []
    for k, band in enumerate(trials):
        marks = spans(dark[y0 + round(band.mean()), x0:x1])  # a tick through its mid row
        width = np.median([m.size for m in marks])
        # a run wider than one tick is that many ticks abutting, as at the odour's onset
        px = np.concatenate([
            m[0] + (np.arange(n) + 0.5) * m.size / n
            for m in marks for n in [max(1, round(m.size / width))]
        ]) + x0  # fmt: skip
        t = np.polyval(to_ms, px)
        times += [(name, k, v) for v in t]
        draw += [(x, y0 + band.mean()) for x in px]
        isis.append(np.diff(t))
        hz = 1000 / isis[-1]
        stats.append((hz.mean(), hz[-EDGE_ISIS:].mean() / hz[:EDGE_ISIS].mean(), t[0],
                      t[0] / isis[-1][:FIRST_ISIS].mean(), t.size))  # fmt: skip
    rate, ratio, latency, over_first, count = np.array(stats).T
    # The intervals' spread about the trials' shared profile: the noise, clear of any trend.
    grid = np.array([i[: min(map(len, isis))] for i in isis])
    cv = (grid - grid.mean(0)).std(1) / grid.mean(1)
    sem = lambda v: v.std(ddof=1) / np.sqrt(v.size)  # noqa: E731 - across the panel's trials
    rows = [(f"{name} rate", rate, "Hz"), (f"{name} final over initial rate", ratio, ""),
            (f"{name} first-spike latency", latency, "ms"),
            (f"{name} latency over first intervals", over_first, ""),
            (f"{name} interval CV about the trial mean", cv, ""),
            (f"{name} spikes", count, "")]  # fmt: skip
    columns = ["observable", "glomerulus", "value", "sem", "n", "unit"]
    df = pd.DataFrame([(k, "", v.mean(), sem(v), v.size, u) for k, v, u in rows], columns=columns)
    df["source"] = "Kazama and Wilson 2008 Fig 8B, 8C"
    spikes = pd.DataFrame(times, columns=["panel", "trial", "t_ms"])
    return df, spikes, {"path": path, "spikes": draw}


def hold_panel() -> tuple[pd.DataFrame, dict]:
    """Gouwens Fig 1C: one PN's voltage under three holding currents, per ink."""
    # A column's median ink row ignores a spike one pixel wide; the SD is the columns' MAD, and
    # a spike count is a floor, since 9 ms a pixel merges any two spikes nearer than that.
    path, (x0, x1), axis_mv, inks = HOLD_PANEL
    im = image(path)
    dark = (im < INK).all(-1)
    ax = x0 - 40 + int(np.argmax(dark[:, x0 - 40 : x0].sum(0)))
    rows_ax = np.flatnonzero(dark[:, ax])
    per_mv = (rows_ax.max() - rows_ax.min()) / (axis_mv[0] - axis_mv[1])
    rows, reads = [], []
    for hold_pa, (lo, hi) in inks.items():
        ink = np.all([(im[..., k] >= a) & (im[..., k] <= b)
                      for k, (a, b) in enumerate(zip(lo, hi, strict=True))], 0)  # fmt: skip
        ink[HOLD_ROWS:] = False
        cols = [x for x in range(x0, x1) if ink[:, x].any()]
        mid = np.array([np.median(np.flatnonzero(ink[:, x])) for x in cols])
        tall = np.array([np.ptp(np.flatnonzero(ink[:, x])) for x in cols])
        mv = axis_mv[0] - (mid - rows_ax.min()) / per_mv
        sd = 1.4826 * np.median(np.abs(mv - np.median(mv)))
        spikes = int((tall > SPIKE_MV * per_mv).sum())
        rows += [
            (f"voltage at {hold_pa:.0f} pA", "DM1", float(np.median(mv)), sd, len(cols), "mV"),
            (f"spike columns at {hold_pa:.0f} pA", "DM1", spikes, np.nan, len(cols), ""),
        ]
        reads.append((ax, [rows_ax.min() + (axis_mv[0] - np.median(mv)) * per_mv]))
    df = pd.DataFrame(rows, columns=["observable", "glomerulus", "value", "sem", "n", "unit"])
    return df.assign(source="Gouwens and Wilson 2009 Fig 1C"), {"path": path, "columns": reads}


def summary(traces: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The observables the traces give, one row each, beside the text's numbers."""
    rows = []
    i, v = traces["2A uEPSC"].value.to_numpy(), traces["2A uEPSP"].value.to_numpy()
    rows += [("uEPSC peak", "VM2", -i.min(), np.nan, 1, "pA"),
             ("uEPSC charge", "VM2", -i.sum() * kazama.SAMPLE_MS, np.nan, 1, "pA ms"),
             ("uEPSP peak", "VM2", v.max(), np.nan, 1, "mV"),
             ("uEPSP half-width", "VM2", (v > v.max() / 2).sum() * kazama.SAMPLE_MS, np.nan, 1,
              "ms")]  # fmt: skip
    spontaneous = traces["2C spontaneous"].value.to_numpy()
    onsets, amplitudes = kazama.detect(spontaneous)
    seconds = spontaneous.size * kazama.SAMPLE_MS / 1000
    rows += [("event rate", "DM4", onsets.size / seconds, np.sqrt(onsets.size) / seconds,
              onsets.size, "events/s"),
             ("event amplitude", "DM4", amplitudes.mean(), amplitudes.std(), amplitudes.size,
              "pA")]  # fmt: skip
    _, evoked = kazama.detect(traces["2C evoked"].value.to_numpy())
    rows.append(("evoked 4 Hz amplitude", "DM4", evoked.max(), np.nan, 1, "pA"))
    rows.append(("voltage SD", "", traces["7A whole-cell"].value.std(), np.nan, 1, "mV"))
    df = pd.DataFrame(rows, columns=["observable", "glomerulus", "value", "sem", "n", "unit"])
    df["source"] = np.where(df.observable == "voltage SD", "Gouwens and Wilson 2009 Fig 7A",
                            "Kazama and Wilson 2008 Fig 2")  # fmt: skip
    text = pd.DataFrame([(k, "", *v, "") for k, v in TEXT.items()], columns=df.columns[:6])
    text["source"] = "Kazama and Wilson 2008 text"
    return pd.concat([df, text], ignore_index=True)


def draw_reads(pen: ImageDraw.ImageDraw, d: dict) -> None:
    """A bar panel's tops and whiskers, a marker panel's centres, a column panel's crossings."""
    if "markers" in d:
        for cx, cy, up, down in d["markers"]:
            pen.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=(0, 90, 255))
            pen.line((cx - 6, up, cx + 6, up), fill=(0, 160, 0), width=2)
            pen.line((cx - 6, down, cx + 6, down), fill=(0, 160, 0), width=2)
        return
    if "spikes" in d:
        for x, y in d["spikes"]:
            pen.line((x, y - 14, x, y - 9), fill=(255, 0, 0), width=1)
        return
    if "columns" in d:
        for px, ys in d["columns"]:
            for y in ys:
                pen.line((px - 8, y, px + 8, y), fill=(0, 90, 255), width=2)
        return
    for cx, top, whisker in d["bars"]:
        pen.line((cx - 8, top, cx + 8, top), fill=(0, 90, 255), width=2)
        pen.line((cx - 4, whisker, cx + 4, whisker), fill=(0, 90, 255), width=2)
    ax, ticks = d["axis"]
    for y in ticks:
        pen.line((ax - 6, y, ax + 6, y), fill=(0, 160, 0), width=2)


def overlay(draws: dict[str, dict], bar_draws: dict[str, dict]) -> None:
    """The read traces in red, the bars' tops and whiskers in blue, the scale bars in green."""
    sheets: dict[str, Image.Image] = {}
    for d in draws.values():
        img = sheets.setdefault(d["path"], Image.open(d["path"]).convert("RGB"))
        pen = ImageDraw.Draw(img)
        pen.line(list(zip(d["xs"].tolist(), d["ys"].tolist(), strict=True)), fill=(255, 0, 0))
        bx, by, pv, ph = d["bar"]
        pen.line((bx, by, bx, by - pv), fill=(0, 160, 0), width=2)
        pen.line((bx, by, bx + ph, by), fill=(0, 160, 0), width=2)
    for d in bar_draws.values():
        img = sheets.setdefault(d["path"], Image.open(d["path"]).convert("RGB"))
        draw_reads(ImageDraw.Draw(img), d)
    tiles = list(sheets.values())
    sheet = Image.new("RGB", (max(t.width for t in tiles), sum(t.height for t in tiles)), "white")
    at = 0
    for t in tiles:
        sheet.paste(t, (0, at))
        at += t.height
    sheet.save(OVERLAY)


def main() -> int:
    """Nonzero unless the reads reproduce the text's uEPSP and DM4 amplitudes and Fig 4's VM2."""
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    traces, draws = {}, {}
    for name in TRACE_PANELS:
        traces[name], draws[name] = read_trace(name)
        bx, by, pv, ph = draws[name]["bar"]
        print(f"{name:16s} {traces[name].t_ms.iloc[-1]:6.0f} ms over {draws[name]['xs'].size} px; "
              f"bar {pv:.0f} px vertical, {ph:.0f} px horizontal at ({bx}, {by})")  # fmt: skip
    table = summary(traces)
    bar_tables, bar_draws = {}, {}
    for name in BAR_PANELS:
        bar_tables[name], bar_draws[name] = bars(name)
    for name in MARKER_PANELS:
        bar_tables[name], bar_draws[name] = markers(name)
    for name in COLUMN_PANELS:
        bar_tables[name], bar_draws[name] = columns(name)
    bar_tables["1C holds"], bar_draws["1C holds"] = hold_panel()
    spikes = {}
    for name in RASTER_PANELS:
        bar_tables[name], spikes[name], bar_draws[name] = raster(name)
    table = pd.concat([table, *bar_tables.values()], ignore_index=True)
    overlay(draws, bar_draws)
    table.to_parquet(OUT, index=False)
    pd.concat(spikes.values(), ignore_index=True).to_parquet(RASTER, index=False)
    pd.concat(traces.values(), ignore_index=True).to_parquet(TRACES, index=False)
    print(table.round(3).to_string(index=False))
    unique = table.t_ms.isna() & table.v_mv.isna()
    at = table[unique].set_index(["observable", "glomerulus"]).value
    epsp = bar_tables["4B uEPSP"]
    checks = {
        "uEPSP text": float((epsp.value * epsp.n).sum() / epsp.n.sum()),
        "spontaneous EPSC": float(at[("event amplitude", "DM4")]),
        "evoked 4 Hz EPSC": float(at[("evoked 4 Hz amplitude", "DM4")]),
    }
    ok = True
    for name, got in checks.items():
        want, tol = TEXT[name][0], TOLERANCE[name]
        ok &= abs(got - want) <= tol
        print(f"  {name}: read {got:.2f} against the text's {want} +- {tol}")
    sem = table[unique].set_index(["observable", "glomerulus"])["sem"]  # `.sem` is a method
    for from_trace, from_bar in TRACE_VS_BAR:
        got, want, tol = at[(from_trace, "VM2")], at[(from_bar, "VM2")], 2 * sem[(from_bar, "VM2")]
        ok &= abs(got - want) <= tol
        print(f"  {from_trace} in VM2: Fig 2A's trace {got:.2f} against Fig 4's bar {want:.2f} "
              f"+- {tol:.2f}")  # fmt: skip
    width = float(at[("uEPSP half-width", "VM2")])
    print(f"  uEPSP half-width: {width:.0f} ms (Nagel 2015 reads this figure as about "
          f"{kazama.NAGEL_HALF_WIDTH_MS:.0f}); a read, not a pin")  # fmt: skip
    train = bar_tables["8F train"].set_index(["observable", "t_ms"]).value
    tenth = float(train[("train 20 Hz", 450.0)]) / 100
    tail = float(train["train 50 Hz"].iloc[-5:].mean())
    ok &= abs(tenth - operating.TRAIN_TENTH) <= TRAIN_TOLERANCE and abs(tail) <= TRAIN_TAIL
    print(f"  Fig 8F: the 20 Hz tenth over first {tenth:.2f} against the by-eye "
          f"{operating.TRAIN_TENTH} +- {TRAIN_TOLERANCE}; the 50 Hz tail {tail:.0f}% within "
          f"{TRAIN_TAIL:.0f} of 0")  # fmt: skip
    fv = bar_tables["7C rate"]
    ok &= fv.value.is_monotonic_increasing and (fv.n >= CROSSINGS).all()
    print("  Fig 7C: the whole-cell rate at " + ", ".join(
        f"{r.v_mv:.0f} mV {r.value:.1f} +- {r.sem:.1f} (n {r.n:.0f})" for r in fv.itertuples())
        + f"; rising, at least {CROSSINGS} curves per column")  # fmt: skip
    step, odour = (float(at[(f"{k} final over initial rate", "")]) for k in RASTER_PANELS)
    hz = float(at[("current step rate", "")])
    ok &= hz > STEP_HZ and step >= 1 and odour < ODOUR_RATIO
    print(f"  Fig 8C: the step fires {hz:.1f} Hz against the text's over {STEP_HZ:.0f} and ends at "
          f"{step:.3f} of its start, no decline (the text's {STEP_RATIO} is 8 cells' mean); "
          f"Fig 8B's odour ends at {odour:.3f}, under {ODOUR_RATIO}")  # fmt: skip
    print(f"-> {OUT}, {TRACES}, {RASTER}; check {OVERLAY}: {'ok' if ok else 'DRIFT'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
