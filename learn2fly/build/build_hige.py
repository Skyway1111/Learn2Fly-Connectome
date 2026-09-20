"""Hige 2015 digitized: Fig S2's burst per light pulse, Fig 3D's charge, Fig 4's spikes and charge."""

# ruff: noqa: T201 - the printed table is the gate

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

from learn2fly import DATA
from learn2fly.build import build_handler as bh

D = f"{DATA}/"
PDF = D + "papers/hige-2015/NIHMS736536-supplement.pdf"
PAGE = 3  # Figure S2's page; its one embedded image is the figure at 2,175 px wide
FIGURE = D + "hige-2015/figure-s2.png"
MAIN_PDF = D + "papers/hige-2015/main.pdf"
MAIN_PAGE = 7  # Figure 4's page, Neuron 88 p991; its one embedded image is 2,033 px wide
FIGURE4 = D + "hige-2015/figure-4.png"
FIG3_PAGE = 6  # Figure 3's page, Neuron 88 p990; its one embedded image is 996 px wide
FIGURE3 = D + "hige-2015/figure-3.png"
OUT = D + "hige-2015/hige.parquet"
OVERLAY = D + "hige-2015/overlay-fig-s2.png"
OVERLAY4 = D + "hige-2015/overlay-fig-4.png"
OVERLAY3 = D + "hige-2015/overlay-fig-3.png"
FIGURE1 = D + "hige-2015/figure-1-source.png"
BASELINE_OUT = D + "hige-2015/baseline.parquet"
# S2D: the spike count one 1 ms pulse evokes per cell, one column per driver, by cell type.
S2D_BOX = (1780, 60, 2140, 580)  # x0, y0, x1, y1 on the figure
S2D_TICKS = (0.0, 5.0, 10.0, 15.0, 20.0)
DRIVERS = {"MB320C": 1895, "MB099C": 2010}  # each driver's column; a marker sits nearest one
CELLS = {
    "PPL1-g1pedc": (255, 0, 255),
    "PPL1-a'2a2": (0, 255, 0),
    "PPL1-a'3": (0, 0, 255),
    "PPL1-g2a'1": (178, 178, 178),
}  # fill colours; PPL1-a3's white fill is not read
TONE = 12  # a fill pixel lies within this of its colour on every channel
MARKER_PX = 13  # a marker's diameter; a taller blob is a stack of overlapping markers
# S2A: PPL1-g1pedc's response to four 1 ms pulses at 2 Hz, ten trials' rasters below the trace.
S2A_BOX = (0, 380, 560, 530)  # the rasters
PULSE_MS = 500.0  # the red pulse lines calibrate time; the 200 ms scale bar is the check
BAR_BOX, BAR_MS = (460, 210, 520, 270), 200.0
RED = ((180, 0, 0), (255, 90, 90))
LINE_PX = 50  # a pulse line is at least this many red rows in a column
TICK = 130  # a raster tick is darker than this on every channel, 3 to 16 rows tall, 5 wide
TICK_ROWS, TICK_WIDE = (3, 16), 5
TRIAL_PX = 3  # ticks within this many rows share a trial
BAR_TOLERANCE = 0.10  # the scale bar's 200 ms against the pulse spacing's calibration
CELLS_PER_DRIVER, G1PEDC_CELLS = 9, 4  # S2D's legend: n 9 per driver; the magenta markers
# Fig 4E and 4H: spike count and EPSC charge from the same six cells, the observation map's
# pin (transduction-audit.md). Per entry: the CS+ box, the CS- box, the y ticks bottom to top.
FIG4 = {
    "spikes": ((880, 700, 1070, 900), (1090, 700, 1280, 900), (0.0, 50.0, 100.0, 150.0)),
    "charge pC": ((1505, 700, 1750, 900), (1765, 700, 2000, 900), (0.0, 100.0, 200.0, 300.0)),
}
# Fig 3D: the cesium pipette's charge, n 5. Its minor ticks read 100 and 300; the MCH panel's zero
# tick merges with the axis end, so that panel calibrates on its four drawn ticks.
FIG3 = {"cs+": ((190, 1040, 470, 1232), (0.0, 100.0, 200.0, 300.0, 400.0)),
        "cs-": ((675, 1040, 960, 1232), (100.0, 200.0, 300.0, 400.0))}  # fmt: skip
F3D_REDUCTION = (0.90, 0.037)  # Hige's text: charge transfer fell 90% +- 3.7% under the CS+
FILL = {"pre": (78, 54, 255), "post": (255, 127, 1)}  # each bar's fill, blue then orange
FILL_TONE = 40  # a fill pixel lies within this of its colour on every channel
OUTLINE_PX = 2.5  # the black edge over a bar's fill; the value is that edge's centre
BAR_INSET = 6  # of a bar's width, the columns at each end a grey per-fly line may notch
CAP = 60  # an error bar's cap is darker than this on every channel; the grey per-fly lines are not
F1F_PRE_SPIKES = 118.0  # Fig 1F's pre-pairing count, n 7; Fig 4E's n 6 within SPIKE_TOLERANCE
SPIKE_TOLERANCE = 0.10
# 4H has no pre-charge number in Hige's text. Its only external anchor is the order of
# magnitude: EPSCs "typically exceeded 200 pA" sustained over the 0 to 1.4 s counting window.
F3_PRE_CHARGE_PC = 280.0
CHARGE_TOLERANCE = 2.0  # a factor, not a fraction: the anchor is an order of magnitude
THRESHOLD_TOLERANCE = 0.05  # the two odours' fitted thresholds agree within this


def figure(pdf: str, page: int, out: str) -> np.ndarray:
    """The page's native image, extracted once from the PDF."""
    if not Path(out).exists():
        import fitz  # noqa: PLC0415 - pymupdf, only when the extraction runs

        doc = fitz.open(pdf)
        xref = doc[page - 1].get_images()[0][0]
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fitz.Pixmap(fitz.csRGB, fitz.Pixmap(doc, xref)).save(out)
    return np.asarray(Image.open(out).convert("RGB")).astype(int)


def s2d(im: np.ndarray) -> tuple[list[dict], list[tuple[int, float]]]:
    """Every coloured marker's count and driver; overlapping markers split by their stack."""
    x0, y0, x1, y1 = S2D_BOX
    box = im[y0:y1, x0:x1]
    ink = bh.axis_ink(box)
    col = bh.axis_column(ink, "left")
    (a, b), rows = bh.y_axis(ink, col, S2D_TICKS)
    out = []
    for cell, colour in CELLS.items():
        mask = (np.abs(box - np.array(colour)) <= TONE).all(2)
        labels = ndimage.label(ndimage.binary_closing(mask, np.ones((5, 5))))[0]
        for k, (r, c) in enumerate(ndimage.find_objects(labels), 1):
            blob = labels[r, c] == k
            if blob.sum() < 0.25 * MARKER_PX**2:
                continue  # a legend marker's fragment or a stroke, not a marker in the box
            n = max(1, round(blob.shape[0] / MARKER_PX))
            centres = r.start + np.linspace(MARKER_PX / 2, blob.shape[0] - MARKER_PX / 2, n)
            x = x0 + (c.start + c.stop) / 2
            driver = min(DRIVERS, key=lambda d: abs(DRIVERS[d] - x))
            out += [
                {
                    "panel": "S2D",
                    "series": cell,
                    "x": driver,
                    "value": a + b * y,
                    "sem": np.nan,
                    "px": (x, y0 + y),
                }
                for y in centres
            ]
    return out, [(x0 + col, y0 + r) for r in rows]


def s2a(im: np.ndarray) -> tuple[list[dict], list[tuple[float, float]], float]:
    """Per pulse over the ten trials: the burst's spike count and its last spike's latency."""
    x0, y0, x1, y1 = S2A_BOX
    red = ((im[:y0, x0:x1] >= RED[0]) & (im[:y0, x0:x1] <= RED[1])).all(2)
    lines = [(s + e - 1) / 2 for s, e in bh.runs(red.sum(0) > LINE_PX)]
    px_per_ms = np.mean(np.diff(lines)) / PULSE_MS
    dark = (im[y0:y1, x0:x1] < TICK).all(2)
    labels = ndimage.label(dark)[0]
    ticks = []
    for r, c in ndimage.find_objects(labels):
        if TICK_ROWS[0] <= r.stop - r.start <= TICK_ROWS[1] and c.stop - c.start <= TICK_WIDE:
            ticks.append(((r.start + r.stop) / 2, (c.start + c.stop) / 2))
    t = np.array(sorted(ticks))
    trials = np.split(t, np.flatnonzero(np.diff(t[:, 0]) > TRIAL_PX) + 1)
    counts, last = np.zeros((len(trials), len(lines))), np.zeros((len(trials), len(lines)))
    for i, trial in enumerate(trials):
        for j, line in enumerate(lines):
            end = lines[j + 1] if j + 1 < len(lines) else x1
            inside = trial[(trial[:, 1] >= line) & (trial[:, 1] < end), 1]
            counts[i, j] = inside.size
            last[i, j] = (inside.max() - line) / px_per_ms
    out = []
    for j, line in enumerate(lines):
        for series, values in (("spikes per pulse", counts[:, j]), ("burst ms", last[:, j])):
            out.append({"panel": "S2A", "series": series, "x": f"pulse{j + 1}",
                        "value": values.mean(), "sem": values.std(ddof=1) / np.sqrt(values.size),
                        "px": (x0 + line, y0 + t[:, 0].mean())})  # fmt: skip
    bar = bh.arm_px(im, BAR_BOX, vertical=False) - 2  # the bar's extent less its line caps
    return out, [(x0 + line, y0) for line in lines], bar / px_per_ms


def bars(im: np.ndarray, box: tuple[int, int, int, int], ticks: tuple[float, ...]) -> tuple:
    """One panel's pre and post bars in its own units, each with its SEM and the pixels read."""
    x0, y0, x1, y1 = box
    panel = im[y0:y1, x0:x1]
    ink = bh.axis_ink(panel)
    col = bh.axis_column(ink, "left")
    rows = bh.tick_rows(ink, col)
    if len(rows) == len(ticks) - 1:  # the zero tick coincides with the axis line's own end
        rows = [*rows, float(bh.longest_run(ink[:, col])[1] - 1)]
    a, b = bh.calibrate(rows, ticks[::-1])  # rows grow downward: the top tick first
    out = {}
    for phase, colour in FILL.items():
        fill = (np.abs(panel - np.array(colour)) <= FILL_TONE).all(2)
        wide = np.flatnonzero(fill.any(0))
        inset = max(1, (wide[-1] - wide[0]) // BAR_INSET)
        # A grey line can cross a short bar's every fill row, so an empty column is skipped.
        tops = [c[0] for x in range(wide[0] + inset, wide[-1] - inset)
                if (c := np.flatnonzero(fill[:, x])).size]  # fmt: skip
        top = float(np.median(tops)) - OUTLINE_PX
        # The upper cap: the nearest dark horizontal run above the fill across the centre column,
        # a run that touches the cut being the bar's own outline.
        centre = (wide[0] + wide[-1]) // 2
        dark = bh.runs((panel[: int(top), centre - 1 : centre + 2] < CAP).all(2).all(1))
        caps = [r for r in dark if r[1] < int(top)]
        cap = (caps[-1][0] + caps[-1][1] - 1) / 2 if caps else np.nan
        out[phase] = (a + b * top, b * (cap - top), (x0 + centre, y0 + top), y0 + cap)
    return out, [(x0 + col, y0 + r) for r in rows]


def fig4(im: np.ndarray) -> tuple[list[dict], list[tuple[float, float]]]:
    """Each observable's pre and post bar per odour, the CS+ panel then the CS- panel."""
    out, ticks = [], []
    for unit, (plus, minus, values) in FIG4.items():
        for odour, box in (("cs+", plus), ("cs-", minus)):
            read, marks = bars(im, box, values)
            ticks += marks
            out += [{"panel": "4E" if unit == "spikes" else "4H", "series": f"{odour} {unit}",
                     "x": phase, "value": value, "sem": sem, "px": px, "cap": cap}
                    for phase, (value, sem, px, cap) in read.items()]  # fmt: skip
    return out, ticks


def fig3(im: np.ndarray) -> tuple[list[dict], list[tuple[float, float]]]:
    """Fig 3D's pre and post charge per odour under the cesium pipette, OCT the CS+."""
    out, ticks = [], []
    for odour, (box, values) in FIG3.items():
        read, marks = bars(im, box, values)
        ticks += marks
        out += [{"panel": "3D", "series": f"{odour} charge pC", "x": phase, "value": value,
                 "sem": sem, "px": px, "cap": cap}
                for phase, (value, sem, px, cap) in read.items()]  # fmt: skip
    return out, ticks


def threshold(df: pd.DataFrame, odour: str) -> tuple[float, float, float]:
    """Post over pre on each observable, and the spike threshold on the charge axis it implies."""
    # Hige counts spikes above a threshold the charge must cross, so the normalized spike
    # count is (c - t) / (1 - t) in the normalized charge c: one t solves each odour.
    ratio = {}
    for panel in ("4E", "4H"):
        bar = df[(df.panel == panel) & df.series.str.startswith(odour)].set_index("x").value
        ratio[panel] = bar["post"] / bar["pre"]
    spikes, charge = ratio["4E"], ratio["4H"]
    return spikes, charge, (charge - spikes) / (1 - spikes)


def overlay(source: str, out: str, rows: list[dict], ticks: list, lines: list = ()) -> None:
    im = Image.open(source).convert("RGB")
    draw = ImageDraw.Draw(im)
    for x, y in ticks:
        draw.line((x - 6, y, x + 6, y), fill="red")
    for x, y in lines:
        draw.line((x, y, x, y + 150), fill="blue")
    for r in rows:
        x, y = r["px"]
        if r["panel"] == "S2D":
            draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline="red", width=2)
        elif r["panel"] in ("3D", "4E", "4H"):
            draw.line((x - 30, y, x + 30, y), fill="red", width=3)
            if np.isfinite(r["cap"]):
                draw.line((x - 15, r["cap"], x + 15, r["cap"]), fill="green", width=2)
    im.save(out)


def baseline_rasters(supplement: np.ndarray, main: np.ndarray) -> pd.DataFrame:
    """Pre-stimulus raster windows, visually checked against S2A and Fig 1D/H."""
    # Bounds stop at the first light or valve onset. Trial strips include their full raster
    # height; no dark pixel or tick is present before these stimuli in the source exemplars.
    boxes = [("S2A", "PPL101", supplement, (40, 380, 63, 530), 10),
             ("1D OCT", "MBON11", main, (930, 352, 983, 421), 5),
             ("1D MCH", "MBON11", main, (1211, 352, 1264, 421), 5),
             ("1H OCT", "MBON11", main, (930, 880, 978, 949), 5),
             ("1H MCH", "MBON11", main, (1211, 880, 1263, 949), 5)]
    rows = []
    for panel, cell, image, (x0, y0, x1, y1), trials in boxes:
        dark = (image[y0:y1, x0:x1] < TICK).all(2)
        ticks = sum(TICK_ROWS[0] <= r.stop-r.start <= TICK_ROWS[1]
                    and c.stop-c.start <= TICK_WIDE
                    for r, c in ndimage.find_objects(ndimage.label(dark)[0]))
        rows.append({"panel": panel, "type": cell, "trials": trials, "spikes": ticks,
                     "dark_pixels": int(dark.sum()), "box": f"{x0},{y0},{x1},{y1}",
                     "fano": np.nan, "scored": False})
    return pd.DataFrame(rows)


def main() -> int:
    """Nonzero unless MB320C shows nine markers, four of them g1pedc, and the scale bar agrees."""
    im = figure(PDF, PAGE, FIGURE)
    baseline = baseline_rasters(im, figure(MAIN_PDF, 3, FIGURE1))
    baseline.to_parquet(BASELINE_OUT, index=False)
    print(baseline.to_string(index=False))
    print("Pre-stimulus counts are exemplars under a hold. Zero events identify no Fano factor "
          "and no positive population resting rate.")
    points, ticks = s2d(im)
    bursts, lines, bar_ms = s2a(im)
    main_im = figure(MAIN_PDF, MAIN_PAGE, FIGURE4)
    paired, ticks4 = fig4(main_im)
    clamped, ticks3 = fig3(figure(MAIN_PDF, FIG3_PAGE, FIGURE3))
    rows = points + bursts + paired + clamped
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("px", "cap")} for r in rows])
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    overlay(FIGURE, OVERLAY, rows, ticks, lines)
    overlay(FIGURE4, OVERLAY4, paired, ticks4)
    overlay(FIGURE3, OVERLAY3, clamped, ticks3)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    per_driver = df[df.panel == "S2D"].groupby("x").size()
    g1 = df[(df.panel == "S2D") & (df.series == "PPL1-g1pedc")].value
    first = df[(df.panel == "S2A") & (df.series == "spikes per pulse")].value
    burst = df[(df.panel == "S2A") & (df.series == "burst ms")].value
    print(
        f"\nS2D: markers per driver {dict(per_driver)}; PPL1-g1pedc n {g1.size}, spikes per "
        f"1 ms pulse {g1.round(1).tolist()}, mean {g1.mean():.2f}, median {g1.median():.2f}"
    )
    print(
        f"S2A: spikes per pulse {first.round(1).tolist()}, mean {first.mean():.2f}; the "
        f"burst's last spike at {burst.round(0).tolist()} ms, mean {burst.mean():.0f} ms; "
        f"the 200 ms bar reads {bar_ms:.0f} ms by the pulse spacing"
    )
    fitted = {odour: threshold(df, odour) for odour in ("cs+", "cs-")}
    pre = {panel: df[(df.panel == panel) & df.series.str.startswith("cs+") & (df.x == "pre")]
           .value.iloc[0] for panel in ("4E", "4H")}  # fmt: skip
    for odour, (spikes, charge, t) in fitted.items():
        print(
            f"Fig 4 {odour}: spikes fall {1 - spikes:.1%} and charge {1 - charge:.1%} in the "
            f"same six cells; the spike threshold on the charge axis is {t:.3f}"
        )
    spikes_off, charge_factor = pre["4E"] / F1F_PRE_SPIKES, pre["4H"] / F3_PRE_CHARGE_PC
    print(
        f"Fig 4 anchors: 4E's pre {pre['4E']:.1f} spikes is {spikes_off:.3f} of Fig 1F's "
        f"{F1F_PRE_SPIKES:g}, within {SPIKE_TOLERANCE:.0%}; 4H has no pre-charge number in the "
        f"text, so its {pre['4H']:.0f} pC is checked against 200 pA sustained over 1.4 s, "
        f"{F3_PRE_CHARGE_PC:g} pC, to a factor of {CHARGE_TOLERANCE:g}: {charge_factor:.2f}"
    )
    f3 = df[df.panel == "3D"].set_index(["series", "x"]).value
    fall = 1 - f3["cs+ charge pC", "post"] / f3["cs+ charge pC", "pre"]
    print(
        f"Fig 3D: the cesium pipette's charge, OCT {f3['cs+ charge pC', 'pre']:.1f} to "
        f"{f3['cs+ charge pC', 'post']:.1f} pC, a {fall:.1%} fall against the text's "
        f"{F3D_REDUCTION[0]:.0%} +- {F3D_REDUCTION[1]:.1%}; MCH {f3['cs- charge pC', 'pre']:.1f} "
        f"to {f3['cs- charge pC', 'post']:.1f} pC"
    )
    ok = per_driver.get("MB320C", 0) == CELLS_PER_DRIVER and g1.size == G1PEDC_CELLS
    ok &= abs(fall - F3D_REDUCTION[0]) <= F3D_REDUCTION[1]
    ok &= bool(df[df.panel.isin(["3D", "4E", "4H"])]["sem"].gt(0).all())  # `.sem` is the method
    ok &= g1.min() <= first.iloc[0] <= g1.max() and abs(bar_ms / BAR_MS - 1) <= BAR_TOLERANCE
    ok &= abs(fitted["cs+"][2] - fitted["cs-"][2]) <= THRESHOLD_TOLERANCE
    ok &= abs(spikes_off - 1) <= SPIKE_TOLERANCE
    ok &= 1 / CHARGE_TOLERANCE <= charge_factor <= CHARGE_TOLERANCE
    print(f"declared: PULSE_SPIKES {round(g1.mean())}, BURST_MS {10 * round(burst.mean() / 10):g}; "
          f"{'checks pass' if ok else 'CHECKS FAIL'}")  # fmt: skip
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
