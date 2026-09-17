"""Handler 2019's timing, messenger, receptor and behaviour panels digitized: the rule's data."""

# ruff: noqa: T201 - the printed table is the gate
# file-length-ok: the ten panels' geometry and the extractors they share stay in one home

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

D = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/"
FIGURE = D + "papers/handler-2019/nihms-1739428-f000{}.jpg"  # the PMC render, 1,050 px wide
OUT = D + "handler-2019/handler.parquet"
OVERLAY = D + "handler-2019/overlay-fig{}.png"
# Fig S3A lives in the supplement, whose traces are vector art: the page is rasterized once.
S3_PDF = D + "papers/handler-2019/NIHMS1739428-supplement-Figure_S3.pdf"
S3_RENDER = D + "handler-2019/figure-s3.png"
S3_OVERLAY = D + "handler-2019/overlay-fig-s3.png"
S3_DPI = 200
# The explant's KC-evoked gamma-4 MBON traces: two baselines and ten reads at 0.5 min after one
# forward pairing. The post-backward pair rises into the schematics' rows and is not read.
S3A_BAND = (200, 268)  # rows: below the schematics, down to the traces' shared pre level
S3A_SCALE = (230, 200, 320, 280)  # y0, x0, y1, x1: the box holding the scale bar's two arms
S3A_PER_V = 1.0  # the vertical arm's dF/F; its length in px calibrates every peak
S3A_WIDTH = 40  # px: a trace group is at least this wide, a schematic's stroke narrower
S3A_PRE = 8  # columns of a trace that set its own pre-stimulus level
S3A_LABELS = ("-1 min", "-0.5 min", "0.5 min", "1 min", "1.5 min", "2 min", "2.5 min", "3 min",
              "3.5 min", "4 min", "4.5 min", "5 min")  # fmt: skip
S3A_BASELINE_TOL = 0.05  # the two baseline traces read within this of each other
MAGENTA_S3 = ((150, 0, 120), (255, 140, 255))  # the trace colour on the supplement's render
ISIS = (-6.0, -1.2, -0.6, 0.0, 0.5, 6.0)  # Fig 2E and 5E: DAN start minus KC start, s
BEHAVIOUR_ISIS = (-6.0, -2.0, 0.0, 1.0, 6.0)  # Fig 2A and 2B: DAN start minus odour start, s
# Fig 2E's legend: the change is significant at -1.2, 0 and 0.5 s and not at the other three.
SIGNIFICANT = {-1.2, 0.0, 0.5}
T_CALL = 2.57  # mean over SEM above this reads as the paper's call at n 5 to 6, two-tailed
# Fig 6E's wild-type ratios as the plan read them by eye before this digitizer ran, post over
# pre: forward 0.45 / 1.2 and backward 2.8 / 1.2; the read must land within RATIO_TOLERANCE.
EYEBALL = {"forward": 0.375, "backward": 2.333}
RATIO_TOLERANCE = 0.15
INK = 100  # every channel below: a black trace, a black marker
AXIS = 200  # every channel below and within GREY of each other: an axis line, gray or black
GREY = 25
# Colour boxes (low, high) on the render, from each panel's histogram
COLOURS = {
    "black": ((0, 0, 0), (95, 95, 95)),
    "gray": ((125, 125, 125), (190, 190, 190)),
    "magenta": ((150, 20, 180), (235, 110, 255)),
    "light magenta": ((190, 120, 220), (255, 200, 255)),
    "green": ((20, 110, 80), (90, 180, 150)),
    "light green": ((120, 180, 150), (190, 235, 210)),
    "orange": ((220, 150, 100), (255, 210, 175)),
    "blue": ((115, 120, 215), (190, 190, 255)),
}
TICK_PX = 8  # a tick's length at most; a longer run beside the axis is a line
HALF = 3  # columns either side of a marker's column that its rows are read across
WIDE = 4  # a marker spans this many of the window's columns; an error bar or a line fewer
TALL = 3  # and this many rows; an error bar's cap fewer
BAR = (8, 40)  # a bar's width in px, least and most
AT_ZERO = 3  # px: a bar starts on the zero line
THIN = 2  # px: a bar is at least this tall; a sliver of the axis line or of a fill's edge is not
STEP = 3  # px: adjacent bars part where the fill's edge jumps this much
DOT = 7  # px: a data point on a bar's edge notches it no wider than this
LINEAR_PX = 3.0  # declared columns on a linear axis lie within this of a line in the intervals
TRACE_PX = 12  # a trace's thickness at most; a dashed onset line or a marker is taller
PRE = 15  # columns of a trace that set its pre-stimulus level


class Series(NamedTuple):
    """A point series: its colour, its intervals, their marker columns on the render."""

    colour: str
    isis: tuple[float, ...]
    columns: tuple[int, ...]
    axis: str = "left"


class Panel(NamedTuple):
    """One axes box, its left axis's ticks bottom to top, its right axis's, and its series."""

    figure: int
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 on the render
    y_ticks: tuple[float, ...]
    right_ticks: tuple[float, ...] = ()
    linear: bool = True  # Fig 5E's x axis is broken twice, so its columns are not checked


# The marker columns are the probe's reads of each series' error bars, checked against the
# intervals' linear spacing where the axis is linear and drawn back on the overlays.
PANELS = {
    "2A": Panel(2, (200, 60, 715, 290), (-5.0, 0.0, 5.0)),
    "2B": Panel(2, (740, 20, 1020, 260), (-5.0, 0.0, 5.0)),
    "2E": Panel(2, (740, 300, 1020, 520), (-2.0, -1.0, 0.0, 1.0, 2.0)),
    "5E": Panel(5, (40, 590, 280, 840), (0.0, 0.1, 0.2), (-0.1, 0.0, 0.1, 0.2), linear=False),
    "6B": Panel(6, (860, 5, 1050, 200), (0.0, 0.1, 0.2, 0.3)),
    "6D": Panel(6, (855, 290, 1050, 470), (-0.15, -0.10, -0.05, 0.0)),
    "6E": Panel(6, (280, 510, 415, 730), (0.0, 1.0, 2.0, 3.0)),
    "6F": Panel(6, (600, 510, 735, 730), (0.0, 1.0, 2.0, 3.0)),
    "6G": Panel(6, (895, 510, 1050, 730), (0.0, 1.0, 2.0, 3.0)),
}  # fmt: skip
POINTS = {
    "2E": {"gamma4 MBON dF/F change": Series("black", ISIS, (785, 863, 873, 882, 890, 979))},
    "2B": {"PPL upwind mm": Series("green", BEHAVIOUR_ISIS, (790, 854, 887, 903, 984)),
           "PAM upwind mm": Series("magenta", BEHAVIOUR_ISIS, (790, 854, 887, 903, 984))},
    "5E": {"KC cAMP dR/R": Series("gray", ISIS, (62, 120, 137, 155, 169, 252)),
           "KC ER calcium dF/F": Series("black", ISIS, (62, 120, 137, 155, 169, 252), "right")},
}  # fmt: skip
BARS = {
    # 2A re-plots as bars what 2B holds as points with SEMs: its PPL bars are read as the
    # cross-check; its CsCh bars have no fill colour of their own and PAM's smallest is 3 px.
    "2A": {"PPL upwind mm": "light green"},
    "6B": {"WT KC cAMP dR/R": "gray", "DopR1 KC cAMP dR/R": "orange",
           "DopR2 KC cAMP dR/R": "blue"},
    "6D": {"WT KC ER calcium dF/F": "gray", "DopR1 KC ER calcium dF/F": "orange",
           "DopR2 KC ER calcium dF/F": "blue"},
    "6E": {"WT gamma4 MBON dF/F": "gray"},
    "6F": {"DopR1 gamma4 MBON dF/F": "orange"},
    "6G": {"DopR2 gamma4 MBON dF/F": "blue"},
}  # fmt: skip
# Fig 6D's DopR2 backward bar, +0.005 dF/F, is one row on the render; the gray dashes of its
# zero line are one row too, so the allowance is the blue series' alone.
ONE_ROW = {"DopR2 KC ER calcium dF/F"}
BAR_LABELS = {
    "2A": ("-6", "-2", "0", "1", "6"),  # BEHAVIOUR_ISIS
    "6B": ("forward", "backward"),
    "6D": ("forward", "backward"),
    "6E": ("forward pre", "forward post", "backward pre", "backward post"),
    "6F": ("forward pre", "forward post", "backward pre", "backward post"),
    "6G": ("forward pre", "forward post", "backward pre", "backward post"),
}


class Trace(NamedTuple):
    """One mean trace's box, the boxes of its scale bar's two arms, and the arms' units."""

    figure: int
    box: tuple[int, int, int, int]
    vertical: tuple[int, int, int, int]
    horizontal: tuple[int, int, int, int]
    per_v: float  # the vertical arm's dF/F or dR/R
    per_h: float  # the horizontal arm's seconds


TRACES = {  # Fig 5C's two traces share one scale bar
    "5C forward": Trace(5, (850, 60, 945, 158), (840, 135, 856, 172), (840, 158, 880, 175),
                        0.2, 2.0),
    "5C backward": Trace(5, (960, 60, 1040, 158), (840, 135, 856, 172), (840, 158, 880, 175),
                         0.2, 2.0),
    "5D cAMP 0 s": Trace(5, (640, 268, 745, 385), (176, 330, 196, 400), (176, 380, 236, 402),
                         0.1, 5.0),
    "5D ER -1.2 s": Trace(5, (335, 425, 525, 570), (176, 490, 196, 556), (176, 530, 236, 560),
                          0.05, 5.0),
}  # fmt: skip


def rgb(figure: int) -> np.ndarray:
    return np.asarray(Image.open(FIGURE.format(figure)).convert("RGB")).astype(int)


def coloured(im: np.ndarray, name: str) -> np.ndarray:
    lo, hi = COLOURS[name]
    return ((im >= lo) & (im <= hi)).all(2)


def axis_ink(im: np.ndarray) -> np.ndarray:
    """Gray or black pixels: an axis, its ticks, a frame, a zero line."""
    return (im < AXIS).all(2) & (np.ptp(im, axis=2) < GREY)


def runs(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of each run of True."""
    edges = np.diff(np.concatenate(([0], mask_1d.astype(int), [0])))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))


def longest_run(mask_1d: np.ndarray) -> tuple[int, int]:
    """The longest run's [start, end), (0, 0) when none."""
    return max(runs(mask_1d), key=lambda r: r[1] - r[0], default=(0, 0))


def axis_column(ink: np.ndarray, side: str) -> int:
    """The axis line: the column with the longest vertical ink run on that edge of the box."""
    w = ink.shape[1]
    cols = range(int(0.4 * w)) if side == "left" else range(int(0.75 * w), w)
    return max(cols, key=lambda x: np.diff(longest_run(ink[:, x]))[0])


def tick_rows(ink: np.ndarray, col: int) -> list[float]:
    """Rows where a short run touches the axis column on either side, above the axis's own."""
    # A two-pixel axis puts one ink column beside `col` on every row: the baseline; a tick is
    # longer than that and shorter than a line crossing the axis.
    reach = TICK_PX + 1

    def touching(strip: np.ndarray) -> np.ndarray:  # run length from the axis outward, per row
        return np.argmin(np.concatenate((strip, np.zeros((strip.shape[0], 1), bool)), 1), 1)

    hit = np.zeros(ink.shape[0], bool)
    for strip in (ink[:, max(col - reach, 0) : col][:, ::-1], ink[:, col + 1 : col + 1 + reach]):
        run = touching(strip)
        hit |= (run > np.median(run)) & (run <= TICK_PX)
    return [(a + b - 1) / 2 for a, b in runs(hit)]


def calibrate(px: list[float], values: tuple[float, ...]) -> tuple[float, float]:
    """value = a + b px, fitted over the ticks; the fit must be straight to a pixel."""
    b, a = np.polyfit(px, values, 1)
    if np.abs(np.polyval((b, a), px) - values).max() > abs(b):
        msg = f"ticks at {[round(p) for p in px]} are not linear in {values}"
        raise ValueError(msg)
    return a, b


def y_axis(
    ink: np.ndarray, col: int, values: tuple[float, ...]
) -> tuple[tuple[float, float], list[float]]:
    """The calibration and the rows it used: the ticks, else the axis ends, else both."""
    # Prism draws the axis line from the first tick to the last, so its ends calibrate a panel
    # whose tick marks are missing (Fig 2) or coincide with the ends (Fig 5E's left axis).
    found = tick_rows(ink, col)
    lo, hi = longest_run(ink[:, col])
    ends = [float(lo), float(hi - 1)]
    inside = [r for r in found if lo + 2 < r < hi - 3]
    for rows in (found, ends[:1] + inside + ends[1:]):
        if len(rows) == len(values):
            return calibrate(rows, values[::-1]), rows  # rows grow downward: the top tick last
    return calibrate(ends, (values[-1], values[0])), ends


class Axes(NamedTuple):
    y: tuple[float, float]  # value = a + b row, the left axis
    right: tuple[float, float] | None
    ticks: list[tuple[int, float]]  # every calibration row's (x, y) in the box, for the overlay


def axes(im: np.ndarray, panel: Panel) -> Axes:
    x0, y0, x1, y1 = panel.box
    ink = axis_ink(im[y0:y1, x0:x1])
    col = axis_column(ink, "left")
    y, rows = y_axis(ink, col, panel.y_ticks)
    ticks = [(col, r) for r in rows]
    right = None
    if panel.right_ticks:
        r_col = axis_column(ink, "right")
        right, rows = y_axis(ink, r_col, panel.right_ticks)
        ticks += [(r_col, r) for r in rows]
    return Axes(y, right, ticks)


def marker(mask: np.ndarray, x: int) -> tuple[float, float, int]:
    """The marker near column x: its centre row, half its error bar in rows, its column."""
    # The error bar is the tallest vertical run within HALF of x; on it the marker is the
    # tallest run of rows spanning WIDE columns; a bar without one is symmetric about the mean.
    x = max(range(x - HALF, x + HALF + 1), key=lambda c: np.diff(longest_run(mask[:, c]))[0])
    lo, hi = longest_run(mask[:, x - 1 : x + 2].any(1))
    if hi == lo:
        msg = f"nothing near column {x}"
        raise ValueError(msg)
    window = mask[lo:hi, x - HALF : x + HALF + 1]
    a, b = longest_run(window.sum(1) >= WIDE)
    if b - a < TALL:  # a cap, or a marker too small to span the window: the bar's centre
        a, b = 0, hi - lo
    return lo + (a + b - 1) / 2, (hi - lo) / 2, x


def points(im: np.ndarray, panel: Panel, ax: Axes, series: Series, name: str) -> list[dict]:
    """The series' intervals at their declared columns, the columns checked for linearity."""
    x0, y0, x1, y1 = panel.box
    if panel.linear:
        fit = np.polyfit(series.isis, series.columns, 1)
        if np.abs(np.polyval(fit, series.isis) - series.columns).max() > LINEAR_PX:
            msg = f"{name}: columns {series.columns} are not linear in {series.isis}"
            raise ValueError(msg)
    mask = coloured(im[y0:y1, x0:x1], series.colour)
    axis = ax.y if series.axis == "left" else ax.right
    rows = []
    for isi, column in zip(series.isis, series.columns, strict=True):
        y, sem, x = marker(mask, column - x0)
        rows.append({"series": name, "x": f"{isi:g}", "isi_s": isi,
                     "value": axis[0] + axis[1] * y, "sem": sem * abs(axis[1]),
                     "px": (x, y)})  # fmt: skip
    return rows


def bars(mask: np.ndarray, zero: float, thin: int) -> list[tuple[int, int, float, float]]:
    """Filled bars standing on the zero row as (x0, x1, top, bottom), adjacent ones split."""
    labels = ndimage.label(ndimage.binary_closing(mask, np.ones((1, DOT))))[0]  # across a stroke
    out = []
    for k, (rows, cols) in enumerate(ndimage.find_objects(labels), 1):
        blob = labels[rows, cols] == k
        if blob.shape[1] < BAR[0]:
            continue
        filled = blob.any(0)
        top = np.where(filled, blob.argmax(0), -1).astype(float)  # per column, -1 under a stroke
        bottom = np.where(filled, blob.shape[0] - blob[::-1].argmax(0), -1).astype(float)
        for edge in (top, bottom):
            edge[edge < 0] = np.interp(np.flatnonzero(edge < 0), np.flatnonzero(edge >= 0),
                                       edge[edge >= 0])  # fmt: skip
        smooth = [ndimage.median_filter(e, DOT, mode="nearest") for e in (top, bottom)]  # no dots
        step = (np.abs(np.diff(smooth[0])) > STEP) | (np.abs(np.diff(smooth[1])) > STEP)
        for a, b in runs(~np.concatenate(([False], step))):  # segments between the steps
            t, u = rows.start + np.median(top[a:b]), rows.start + np.median(bottom[a:b])
            near = min(abs(t - zero), abs(u - zero))
            if BAR[0] <= b - a <= BAR[1] and near <= AT_ZERO and u - t >= thin:
                out.append((cols.start + a, cols.start + b, t, u))
    return sorted(out)


def bar_rows(  # noqa: PLR0913 - the panel, its axis, the colour, the labels and the series
    im: np.ndarray, panel: Panel, axis: tuple[float, float], colour: str,
    labels: tuple[str, ...], series: str,
) -> list[dict]:  # fmt: skip
    """The bars of `colour` left to right under `labels`, each read at its end away from zero."""
    x0, y0, x1, y1 = panel.box
    zero = (0.0 - axis[0]) / axis[1]
    found = bars(coloured(im[y0:y1, x0:x1], colour), zero, 1 if series in ONE_ROW else THIN)
    if len(found) != len(labels):
        msg = f"{series}: {len(found)} {colour} bars {found} for {labels}"
        raise ValueError(msg)
    rows = []
    for (a, b, top, bottom), label in zip(found, labels, strict=True):
        end = top if abs(top - zero) > abs(bottom - zero) else bottom
        rows.append({"series": series, "x": label, "isi_s": np.nan,
                     "value": axis[0] + axis[1] * end, "sem": np.nan, "px": ((a + b) / 2, end),
                     "bar": (a, b)})  # fmt: skip
    return rows


def arm_px(im: np.ndarray, box: tuple[int, int, int, int], *, vertical: bool) -> int:
    """A scale bar arm's length in px: the longest ink run along its direction in `box`."""
    x0, y0, x1, y1 = box
    ink = axis_ink(im[y0:y1, x0:x1])
    return max(np.diff(longest_run(line))[0] for line in (ink.T if vertical else ink))


def trace(im: np.ndarray, spec: Trace) -> pd.DataFrame:
    """A mean trace's (t, value) per column from its black ink, calibrated by its scale bar."""
    x0, y0, x1, y1 = spec.box
    v_px = arm_px(im, spec.vertical, vertical=True)
    h_px = arm_px(im, spec.horizontal, vertical=False)
    black = (im[y0:y1, x0:x1] < INK).all(2)
    rows = []
    for x in range(black.shape[1]):
        col = np.flatnonzero(black[:, x])
        if 0 < col.size <= TRACE_PX and (col.size == 1 or np.diff(col).max() == 1):
            rows.append((x, float(np.median(col))))  # one run: the trace, no dashed line
    df = pd.DataFrame(rows, columns=["px", "row"])
    df["t_s"] = df.px * spec.per_h / h_px
    df["value"] = -(df.row - df.row.iloc[:PRE].median()) * spec.per_v / v_px
    return df


def decay(df: pd.DataFrame, sign: float) -> tuple[float, float]:
    """The time constant of the trace's return after its extremum, by a log-linear fit, and it."""
    peak = int(np.argmax(sign * df.value.to_numpy()))
    after = df.iloc[peak:]
    y = sign * after.value.to_numpy()
    keep = y > 0.05 * y[0]
    slope = np.polyfit(after.t_s.to_numpy()[keep], np.log(y[keep]), 1)[0]
    return -1 / slope, float(sign * y[0])


def digitize() -> tuple[pd.DataFrame, dict[int, list]]:
    images = {k: rgb(k) for k in (2, 5, 6)}
    marks: dict[int, list] = {2: [], 5: [], 6: []}
    rows = []
    for name, panel in PANELS.items():
        im = images[panel.figure]
        ax = axes(im, panel)
        marks[panel.figure].append((panel, ax))
        got = [points(im, panel, ax, s, label) for label, s in POINTS.get(name, {}).items()]
        got += [bar_rows(im, panel, ax.y, colour, BAR_LABELS[name], label)
                for label, colour in BARS.get(name, {}).items()]  # fmt: skip
        for r in (r for series in got for r in series):
            rows.append({"panel": name,
                         **{k: v for k, v in r.items() if k not in ("px", "bar")}})  # fmt: skip
            marks[panel.figure].append((panel, r))
    # The traces: the GRAB decay pins tau_d; the cAMP and ER returns are the observables'
    for name, spec in TRACES.items():
        df = trace(images[spec.figure], spec)
        tau, peak = decay(df, -1.0 if "ER" in name else 1.0)
        for x, value in (("tau_s", tau), ("peak", peak), ("samples", float(len(df)))):
            rows.append({"panel": name, "series": "trace", "x": x, "isi_s": np.nan,
                         "value": value, "sem": np.nan})  # fmt: skip
        marks[spec.figure].append((spec, df))
    got, peaks = s3a(render_s3())
    overlay_s3(peaks)
    return pd.DataFrame(rows + got), marks


def render_s3() -> np.ndarray:
    """The supplement's page as pixels, rasterized once: Fig S3A's traces are vector art."""
    if not Path(S3_RENDER).exists():
        import fitz  # noqa: PLC0415 - pymupdf, only when the extraction runs

        Path(S3_RENDER).parent.mkdir(parents=True, exist_ok=True)
        fitz.open(S3_PDF)[0].get_pixmap(dpi=S3_DPI).save(S3_RENDER)
    return np.asarray(Image.open(S3_RENDER).convert("RGB")).astype(int)


def s3a(im: np.ndarray) -> tuple[list[dict], list[tuple[int, int]]]:
    """Fig S3A's twelve traces: each peak in dF/F over its own pre level, and the peak's pixel."""
    # The scale bar is the largest black blob in its box, drawn as one L: its rows are the
    # 1 dF/F arm and its columns the 4 s arm, so the panel calibrates itself.
    y0, x0, y1, x1 = S3A_SCALE
    blobs, count = ndimage.label((im[y0:y1, x0:x1] < INK).all(2))
    arm = max(ndimage.find_objects(blobs), key=lambda sl: int((blobs[sl] > 0).sum()))
    per_v = arm[0].stop - arm[0].start
    top, bottom = S3A_BAND
    band = ((im[top:bottom] >= np.array(MAGENTA_S3[0])).all(2)
            & (im[top:bottom] <= np.array(MAGENTA_S3[1])).all(2))  # fmt: skip
    groups, _ = ndimage.label(band.any(0))
    rows, marks = [], []
    spans = [sl[0] for sl in ndimage.find_objects(groups) if sl[0].stop - sl[0].start >= S3A_WIDTH]
    for span, label in zip(spans, S3A_LABELS, strict=False):
        trace = band[:, span]
        pre = [np.flatnonzero(trace[:, x]) for x in range(min(S3A_PRE, span.stop - span.start))]
        base = float(np.median([column.max() for column in pre if column.size]))
        peak = int(np.flatnonzero(trace.any(1)).min())
        rows.append({"panel": "S3A", "series": "g4 MBON GCaMP dF/F", "x": label,
                     "isi_s": np.nan, "value": (base - peak) * S3A_PER_V / per_v,
                     "sem": np.nan})  # fmt: skip
        marks.append((span.start + int(np.flatnonzero(trace[peak]).mean()), peak + top))
    print(
        f"Fig S3A: {count} black blobs in the scale box, the bar {per_v} px per "
        f"{S3A_PER_V:g} dF/F, {len(spans)} traces of {len(S3A_LABELS)} labelled"
    )
    return rows, marks


def overlay_s3(marks: list[tuple[int, int]]) -> None:
    """Each S3A peak drawn back on the supplement's render."""
    im = Image.open(S3_RENDER).convert("RGB")
    draw = ImageDraw.Draw(im)
    for x, y in marks:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline="red")
    im.save(S3_OVERLAY)


def overlay(marks: dict[int, list]) -> None:
    """The calibration rows, markers, bar ends and traces drawn back on each figure in red."""
    for figure, items in marks.items():
        im = Image.open(FIGURE.format(figure)).convert("RGB")
        draw = ImageDraw.Draw(im)
        for spec, item in items:
            x0, y0 = spec.box[:2]
            if isinstance(item, Axes):
                for x, y in item.ticks:
                    draw.line((x0 + x - 4, y0 + y, x0 + x + 4, y0 + y), fill="red")
            elif isinstance(item, dict):
                x, y = x0 + item["px"][0], y0 + item["px"][1]
                if "bar" in item:
                    draw.line((x0 + item["bar"][0], y, x0 + item["bar"][1], y), fill="red")
                else:
                    draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline="red")
            else:  # a trace
                draw.line([(x0 + px, y0 + row) for px, row in zip(item.px, item.row, strict=True)],
                          fill="red")  # fmt: skip
        im.save(OVERLAY.format(figure))


def main() -> int:
    """Nonzero unless Fig 2E's six calls and Fig 6E's two ratios agree with the read."""
    df, marks = digitize()
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    overlay(marks)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    e = df[df.panel == "2E"].set_index("isi_s")
    t = e.value / e["sem"]  # `sem` is a Series method, so the column is read by key
    calls = {isi: abs(t[isi]) > T_CALL for isi in ISIS}
    ok = all(calls[isi] == (isi in SIGNIFICANT) for isi in ISIS)
    print(f"\nFig 2E, mean over SEM against {T_CALL}: "
          + ", ".join(f"{isi:g} s {t[isi]:.1f}"
                      f"{'*' if isi in SIGNIFICANT else ''}" for isi in ISIS)
          + f"; the six calls {'agree' if ok else 'DISAGREE'}")  # fmt: skip
    wt = df[(df.panel == "6E")].set_index("x").value
    for arm in ("forward", "backward"):
        ratio = wt[f"{arm} post"] / wt[f"{arm} pre"]
        within = abs(ratio / EYEBALL[arm] - 1) <= RATIO_TOLERANCE
        ok &= within
        print(f"Fig 6E wild type {arm}: {wt[f'{arm} pre']:.3f} -> {wt[f'{arm} post']:.3f}, ratio "
              f"{ratio:.3f} against the eyeball {EYEBALL[arm]:.3f}: "
              f"{'within' if within else 'OUTSIDE'} {RATIO_TOLERANCE:.0%}")  # fmt: skip
    s3 = df[df.panel == "S3A"].set_index("x").value
    baselines = [float(s3[label]) for label in S3A_LABELS[:2]]
    agree = abs(baselines[0] / baselines[1] - 1) <= S3A_BASELINE_TOL
    after = [float(s3[label]) for label in S3A_LABELS[2:]]
    rising = all(b >= a for a, b in itertools.pairwise(after))
    ok &= agree and rising and len(s3) == len(S3A_LABELS)
    print(f"Fig S3A baselines {baselines[0]:.3f} and {baselines[1]:.3f} dF/F: "
          f"{'within' if agree else 'OUTSIDE'} {S3A_BASELINE_TOL:.0%}; the ten post-pairing reads "
          f"{'rise' if rising else 'DO NOT rise'} from {after[0] / np.mean(baselines):.3f} to "
          f"{after[-1] / np.mean(baselines):.3f} of baseline")  # fmt: skip
    print(f"-> {OUT}, overlays {OVERLAY.format('*')} and {S3_OVERLAY}: {'ok' if ok else 'DRIFT'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
