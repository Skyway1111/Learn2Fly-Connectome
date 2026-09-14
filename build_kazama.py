"""Kazama and Wilson 2008 Fig 2A, 2C, 4A, 4B, S2 and Gouwens and Wilson 2009 Fig 7A, digitized."""

# ruff: noqa: T201 - the printed table is the gate

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

import kazama

D = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/"
PAPERS = D + "papers/"
FIG2 = PAPERS + "kazama-wilson-2008/nihms50686f2.jpg"
FIG4 = PAPERS + "kazama-wilson-2008/nihms50686f4.jpg"
FIG_S2 = PAPERS + "kazama-wilson-2008/supp_S2.png"  # page 7 of the supplement at 150 dpi
FIG7 = PAPERS + "gouwens-wilson-2009/zns9990964740007.jpg"
OUT = D + "kazama-2008/resting.parquet"
TRACES = D + "kazama-2008/traces.parquet"
OVERLAY = D + "kazama-2008/digitized.png"
INK = 110  # every channel under this is the trace, the axis or a bar
GREY = (120, 200, 25)  # Fig 2A's uEPSP: the mean inside, the channel spread under
COLOUR = 40  # a bar's fill: some channel pair this far apart
MIN_BAR_PX = 200
LINE_PX = 2  # a scale bar's run includes the other bar's width (TRAPS.md)
HEAD = 0.03  # the trace's first columns are its baseline, before the artifact or any event
# Trace panels: the box (x0, y0, x1, y1) holding the trace, the box holding the L-shaped scale
# bar, the bar's values, the ink's colour, the column read (the ink's mean row, or its bottom
# row for a trace whose spikes are excursions) and the label boxes cut out; Fig 2A's one
# vertical bar reads 5 pA for the black trace and 2 mV for the grey one.
TRACE_PANELS = {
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
# The paper's text, the calibration the reads must reproduce: the uEPSP over the 23 cells of
# Fig 4B, DM4's spontaneous and 4 Hz evoked EPSC (n 3), the uEPSC at 0.033 Hz (n 45), Fig S3.
TEXT = {
    "uEPSP text": (6.19, 0.45, 23), "uEPSC text": (29.0, 2.6, 45),
    "spontaneous EPSC": (10.6, 1.2, 3), "evoked 4 Hz EPSC": (10.7, 2.6, 3),
    "mEPSC": (1.71, 0.04, 18),
}  # fmt: skip
TOLERANCE = {"uEPSP text": 0.4, "spontaneous EPSC": 2.4, "evoked 4 Hz EPSC": 5.2}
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


def bi_exponential(t: np.ndarray, i: np.ndarray) -> tuple[float, float, float]:
    """The decay's fast tau, slow tau and the slow component's charge share, a grid fit."""
    # From the peak on, two exponentials and the trace's residual offset; both amplitudes must
    # be positive, the fit the least squares over the grid.
    peak = int(np.argmin(i))
    tt, ii = t[peak:] - t[peak], i[peak:] / i[peak]
    best = None
    for fast in np.arange(2.0, 30.0, 0.5):
        for slow in np.arange(20.0, 400.0, 5.0):
            basis = np.stack((np.exp(-tt / fast), np.exp(-tt / slow), np.ones_like(tt)), 1)
            coefficients, *_ = np.linalg.lstsq(basis, ii, rcond=None)
            a, b, _ = coefficients
            err = ((basis @ coefficients - ii) ** 2).sum()
            if a > 0 and b > 0 and (best is None or err < best[0]):
                best = (err, fast, slow, b * slow / (a * fast + b * slow))
    if best is None:
        msg = "no bi-exponential with positive amplitudes fits the uEPSC's decay"
        raise ValueError(msg)
    return best[1:]


def summary(traces: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The observables the traces give, one row each, beside the text's numbers."""
    rows = []
    epsc, epsp = traces["2A uEPSC"], traces["2A uEPSP"]
    i, v = epsc.value.to_numpy(), epsp.value.to_numpy()
    fast, slow, share = bi_exponential(epsc.t_ms.to_numpy(), i)
    rows += [("uEPSC peak", "VM2", -i.min(), np.nan, 1, "pA"),
             ("uEPSC charge", "VM2", -i.sum() * kazama.SAMPLE_MS, np.nan, 1, "pA ms"),
             ("uEPSC fast tau", "VM2", fast, np.nan, 1, "ms"),
             ("uEPSC slow tau", "VM2", slow, np.nan, 1, "ms"),
             ("uEPSC slow charge share", "VM2", share, np.nan, 1, ""),
             ("uEPSP peak", "VM2", v.max(), np.nan, 1, "mV"),
             ("uEPSP half-width", "VM2", (v > v.max() / 2).sum() * kazama.SAMPLE_MS, np.nan, 1,
              "ms")]  # fmt: skip
    spontaneous = traces["2C spontaneous"].value.to_numpy()
    onsets, amplitudes = kazama.detect(spontaneous)
    seconds = spontaneous.size * kazama.SAMPLE_MS / 1000
    rows += [("event rate", "DM4", onsets.size / seconds, np.sqrt(onsets.size) / seconds,
              onsets.size, "events/s"),
             ("event amplitude", "DM4", amplitudes.mean(), amplitudes.std(), amplitudes.size, "pA"),
             ("event amplitude median", "DM4", np.median(amplitudes), np.nan, amplitudes.size,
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
        pen = ImageDraw.Draw(img)
        for cx, top, whisker in d["bars"]:
            pen.line((cx - 8, top, cx + 8, top), fill=(0, 90, 255), width=2)
            pen.line((cx - 4, whisker, cx + 4, whisker), fill=(0, 90, 255), width=2)
        ax, ticks = d["axis"]
        for y in ticks:
            pen.line((ax - 6, y, ax + 6, y), fill=(0, 160, 0), width=2)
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
    table = pd.concat([table, *bar_tables.values()], ignore_index=True)
    overlay(draws, bar_draws)
    table.to_parquet(OUT, index=False)
    pd.concat(traces.values(), ignore_index=True).to_parquet(TRACES, index=False)
    print(table.round(3).to_string(index=False))
    at = table.set_index(["observable", "glomerulus"]).value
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
    sem = table.set_index(["observable", "glomerulus"])["sem"]  # `Series.sem` is a method
    for from_trace, from_bar in TRACE_VS_BAR:
        got, want, tol = at[(from_trace, "VM2")], at[(from_bar, "VM2")], 2 * sem[(from_bar, "VM2")]
        ok &= abs(got - want) <= tol
        print(f"  {from_trace} in VM2: Fig 2A's trace {got:.2f} against Fig 4's bar {want:.2f} "
              f"+- {tol:.2f}")  # fmt: skip
    width = float(at[("uEPSP half-width", "VM2")])
    print(f"  uEPSP half-width: {width:.0f} ms (Nagel 2015 reads this figure as about "
          f"{kazama.HALF_WIDTH_MS:.0f}); a read, not a pin")  # fmt: skip
    print(f"-> {OUT}, {TRACES}; check {OVERLAY}: {'ok' if ok else 'DRIFT'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
