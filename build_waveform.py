"""Digitize Ache 2019's GF traces and points from the figure JPGs into waveform.TARGETS."""

# ruff: noqa: T201, PLR2004 - the printed table is the gate; the numbers are pixels and colours

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

import waveform

if TYPE_CHECKING:
    from collections.abc import Callable

PAPERS = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/papers/ache-2019/"
HALF_START = np.tan(np.radians(waveform.START_DEG / 2))  # the disc appears r/v / this to contact
COLUMNS = ["kind", "condition", "r_v", "t_ms", "value", "sem"]


def black(im: np.ndarray) -> np.ndarray:
    return (im < 80).all(-1)


def blue(im: np.ndarray) -> np.ndarray:  # Fig 3A's LPLC2 x Kir traces
    return (im[..., 2] > 150) & (im[..., 0] < 120) & (im[..., 1] > 100)


def orange(im: np.ndarray) -> np.ndarray:  # LC4 x Kir
    return (im[..., 0] > 180) & (im[..., 1] > 100) & (im[..., 1] < 190) & (im[..., 2] < 90)


def cyan(im: np.ndarray) -> np.ndarray:  # Fig 2E's LPLC2 x Kir line
    return (im[..., 2] > 150) & (im[..., 0] < 120) & (im[..., 1] > 120)


def blueish(im: np.ndarray) -> np.ndarray:  # Fig 4B's LPLC2 x Kir markers, over the dotted model
    return (im[..., 2] > im[..., 0] + 40) & (im[..., 2] > im[..., 1] + 20) & (im[..., 0] < 150)


# One trace per row: image, condition, r/v, colour, the trace box and the theta box below it as
# (x0, x1, y0, y1) pixels, ms per pixel from the panel's time bar, pixels per mV from its
# voltage bar. A bar's length is its pixel extent minus its line width, the caps. Time is
# self-calibrated from theta; the bar is the check.
TRACES = [
    ("ache-gr3.jpg", "lc4", 10, blue,
     (253, 625, 0, 410), (259, 633, 1035, 1265), 400 / 300, 196.5),
    ("ache-gr3.jpg", "lc4", 20, blue,
     (681, 1125, 0, 410), (688, 1132, 1035, 1265), 400 / 300, 196.5),
    ("ache-gr3.jpg", "lc4", 40, blue,
     (1213, 1828, 0, 410), (1220, 1836, 1035, 1265), 400 / 300, 196.5),
    ("ache-gr3.jpg", "lc4", 80, blue,
     (1891, 2739, 0, 410), (1898, 2747, 1035, 1265), 400 / 300, 196.5),
    ("ache-gr2.jpg", "lplc2", 20, orange,
     (515, 1091, 2550, 2860), (515, 1091, 3805, 4040), 200 / 245, 104.5),
    ("ache-gr4.jpg", "intact", 10, black,
     (128, 428, 1250, 1400), (127, 430, 1455, 1595), 100 / 131, 27.25),
    ("ache-gr4.jpg", "intact", 20, black,
     (490, 788, 1250, 1400), (490, 789, 1455, 1595), 100 / 78, 27.25),
    ("ache-gr4.jpg", "intact", 40, black,
     (832, 1178, 1250, 1400), (831, 1179, 1455, 1595), 100 / 56, 27.25),
    ("ache-gr4.jpg", "intact", 80, black,
     (1227, 1626, 1250, 1400), (1226, 1626, 1455, 1595), 100 / 36, 27.25),
]  # fmt: skip
# Fig 4B, peak time in ms to contact: tick pixel -> value on each axis, then the marker colours.
PEAK_MS_Y = ([56.5, 145.5, 232.5, 326.0, 415.0, 506.5], [50, 0, -50, -100, -150, -200])
PEAK_MS_X = ([10, 20, 40, 80], [1038.5, 1115.5, 1270.5, 1581.0])
PEAK_MS = {"intact": black, "lplc2": orange, "lc4": blueish}
# Fig 2E, peak depolarisation with SEM bars: the y ticks, the r/v columns, the line colours.
PEAK_MV_Y = ([1542.5, 877.5], [0, 6])
PEAK_MV_X = {10: 1616.5, 20: 1847.5, 40: 2078.5, 80: 2309.5}
PEAK_MV_BOX = (1600, 2330, 900, 1520)
PEAK_MV = {"intact": black, "lc4": cyan}
BAR_TOLERANCE = 0.05  # hand-drawn bars; the 36 px bar of Fig 4C at r/v 80 is 3% per pixel
# The pop-on transient, the GF's response to the disc appearing, peaks this long after the disc
# in every trace with LC4 intact, the 19 ms latency plus the rise. It checks the time anchor.
POP_ON_MS = (15.0, 45.0)

_images: dict[str, np.ndarray] = {}


def image(name: str) -> np.ndarray:
    if name not in _images:
        _images[name] = np.asarray(Image.open(PAPERS + name).convert("RGB")).astype(int)
    return _images[name]


def largest(mask: np.ndarray) -> np.ndarray:
    """The connected component with the most pixels."""
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    return lab == (np.bincount(lab.ravel())[1:].argmax() + 1)


def column_y(
    mask: np.ndarray, x0: int, reduce: Callable = np.median
) -> tuple[np.ndarray, np.ndarray]:
    """Columns that hold a pixel, in image coordinates, and the reduced row of each."""
    cols = np.flatnonzero(mask.any(0))
    y = np.array([reduce(np.flatnonzero(mask[:, c])) for c in cols])
    return cols + x0, y


def theta(im: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float]:
    """The disc's appearance column and its 90-degree column, from the theta panel's line."""
    x0, x1, y0, y1 = box
    cols, top = column_y(largest(black(im[y0:y1, x0:x1])), x0, np.min)
    base, height = top[:20].max(), top[:20].max() - top.min()
    start = cols[np.flatnonzero(top < base - 0.05 * height)[0]]
    end = cols[np.flatnonzero(top < top.min() + 0.015 * height)[0]]
    return float(start), float(end)


def trace(row: tuple) -> tuple[pd.DataFrame, float]:
    """One trace as (t_ms to contact, mV), and its self-calibration's deviation from the bar."""
    name, condition, r_v, colour, box, theta_box, bar_ms_px, px_mv = row
    im = image(name)
    x_start, x_end = theta(im, theta_box)
    ms_px = (r_v / HALF_START - r_v) / (x_end - x_start)  # appearance to 90 degrees
    x0, x1, y0, y1 = box
    cols, y = column_y(colour(im[y0:y1, x0:x1]), x0)
    t = -r_v / HALF_START + (cols - x_start) * ms_px
    mv = (np.median(y[t < -r_v / HALF_START - 5]) - y) / px_mv
    df = pd.DataFrame({"t_ms": t, "value": mv}).assign(
        kind="trace", condition=condition, r_v=r_v, sem=np.nan
    )
    return df[COLUMNS], ms_px / bar_ms_px - 1


def axis(ticks: tuple[list[float], list[float]]) -> np.poly1d:
    return np.poly1d(np.polyfit(*ticks, 1))


def peak_ms() -> pd.DataFrame:
    im = image("ache-gr4.jpg")
    to_ms, to_x = axis(PEAK_MS_Y), axis(PEAK_MS_X)
    rows = []
    for condition, colour in PEAK_MS.items():
        for r_v in waveform.SPEEDS:
            x = round(to_x(r_v))
            ys = np.flatnonzero(largest(colour(im[40:560, x - 8 : x + 9])).any(1)) + 40
            rows.append(("peak_ms", condition, r_v, np.nan, float(to_ms(ys.mean())), np.nan))
    return pd.DataFrame(rows, columns=COLUMNS)


def peak_mv() -> pd.DataFrame:
    im = image("ache-gr2.jpg")
    to_mv = axis(PEAK_MV_Y)
    x0, x1, y0, y1 = PEAK_MV_BOX
    rows = []
    for condition, colour in PEAK_MV.items():
        line = largest(colour(im[y0:y1, x0:x1]))
        for r_v, x in PEAK_MV_X.items():
            ys = np.flatnonzero(line[:, round(x) - x0 - 3 : round(x) - x0 + 4].any(1)) + y0
            lo, hi = to_mv(ys.max()), to_mv(ys.min())
            rows.append(("peak_mv", condition, r_v, np.nan, (lo + hi) / 2, (hi - lo) / 2))
    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> int:
    """Nonzero when a trace's time calibration disagrees with its bar or its pop-on latency."""
    points = pd.concat([peak_ms(), peak_mv()])
    times = points[points.kind == "peak_ms"].set_index(["condition", "r_v"]).value
    amps = points[points.kind == "peak_mv"].set_index(["condition", "r_v"])
    print(f"  {'trace':12s}{'samples':>8s}{'ms/px vs bar':>14s}{'pop-on ms':>10s}"
          f"{'peak ms':>9s}{'Fig 4B':>8s}{'peak mV':>9s}{'Fig 2E':>14s}")  # fmt: skip
    ok, frames = True, []
    for row in TRACES:
        df, drift = trace(row)
        frames.append(df)
        condition, r_v = row[1], row[2]
        t, mv = df.t_ms.to_numpy(), df.value.to_numpy()
        early = (t >= -r_v / HALF_START) & (t < -r_v / HALF_START + 60)
        pop_on = t[early][np.argmax(mv[early])] + r_v / HALF_START
        got = waveform.observe(t, mv, r_v)
        fig2e = ""
        if (condition, r_v) in amps.index:
            amp = amps.loc[condition, r_v]
            fig2e = f"{amp['value']:.2f} +- {amp['sem']:.2f}"
        good = abs(drift) <= BAR_TOLERANCE and (
            "LC4" not in waveform.CONDITIONS[condition] or POP_ON_MS[0] <= pop_on <= POP_ON_MS[1]
        )
        ok &= good
        print(f"  {condition + ' ' + str(r_v):12s}{len(df):8d}{drift:+13.1%} {pop_on:9.0f}"
              f"{got['peak_ms']:9.0f}{times[condition, r_v]:8.0f}{got['peak_mv']:9.2f}"
              f"{fig2e:>14s}{'' if good else '   OFF'}")  # fmt: skip
    print("\n  Fig 4B peak ms: " + "; ".join(
        f"{c} " + ", ".join(f"{times[c, r]:.0f}" for r in waveform.SPEEDS) for c in PEAK_MS
    ))  # fmt: skip
    out = pd.concat([*frames, points], ignore_index=True)
    Path(waveform.TARGETS).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(waveform.TARGETS, index=False)
    print(f"{len(out):,} rows -> {waveform.TARGETS}: {'ok' if ok else 'CALIBRATION OFF'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
