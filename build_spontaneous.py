"""Dweck and Carlson 2023 Fig 2D, the spontaneous rate per ORN class, onto MaleCNS's ORN types."""

# ruff: noqa: T201 - the printed table is the gate

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import build_odour
import connectome

PAPERS = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/papers/"
FIGURE = PAPERS + "dweck-carlson-2023/sciadv.adj7032-f2.jpg"
OUT = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/spontaneous.parquet"
PANEL = (0, 455, 764, 650)  # Fig 2D's box in the PMC blob, x0, y0, x1, y1
SLATE = (80, 100, 120)  # the ORN bars' ink: r, g, b below these, b above r by BLUE
BLUE = 20
BLACK = 110  # the axis and its ticks: every channel below
TICK_HZ, TOP_HZ = 5.0, 35.0  # the y axis's tick step and top
MIN_BAR_PX = 4  # a narrower dark run is text
# panel px: the ORN box's dashed edge and its first bottom dash, tinted like a bar on the blob,
# sit left of this; the bitter GRN bars further left; ab1A's bar starts at 114
X_MIN = 105
# The 32 antennal and palp ORN classes in the panel's order, left to right (n 5 each, 100 s
# without airflow); the three bitter-GRN bars before them are the class row in lif.SPONTANEOUS.
CLASSES = [
    "ab1A", "ab1B", "ab1C", "ab1D", "ab2A", "ab2B", "ab3A", "ab3B", "ab4A", "ab4B", "ab5A",
    "ab5B", "ab6A", "ab6B", "ab7A", "ab7B", "ab8A", "ab8B", "ab9A", "ab9B", "ab10A", "ab10B",
    "ai1A", "ai1B", "ai2A", "ai2B", "ai2C", "at1", "pb1A", "pb1B", "pb3A", "pb3B",
]  # fmt: skip
N = 5
# The paper's own summary of the 32 classes (research/physiology-by-family.md "Baseline"): the
# digitizing must reproduce it before a row is trusted. Its lowest bar, ab5B, is one pixel
# tall on the blob, the height of a dash of the box around the bars, so it is read from the
# text's range instead.
MEAN_HZ, RANGE_HZ = 10.7, (0.4, 28.7)
TEXT = {"ab5B": RANGE_HZ[0]}
TOLERANCE_HZ = 0.4
# The check on the table, never a fit: Kazama and Wilson 2008's DM4 ORNs at 4 Hz, VM2's at 7.
KAZAMA = {"DM4": 4.0, "VM2": 7.0}
OSN = re.compile(r"^(ab|ai|at|pb|ac|sac)\d+[A-D]?$")
# The classes Munch and Galizia's table names otherwise: ab9 (Couto 2005, Or69a to D and Or67b
# to VA3) and the intermediate sensilla, the table's at2 and at3 rows, which Lin and Potter
# 2015 reclassified as intermediate and Dweck labels ai1 and ai2 in that order.
RENAMED = {
    "ab9A": "D", "ab9B": "VA3", "at1": "DA1",
    "ai1A": "DC3", "ai1B": "DA3", "ai2A": "DC1", "ai2B": "DA4m", "ai2C": "DA4l",
}  # fmt: skip


def class_to_glomerulus() -> dict[str, str]:
    """OSN class -> glomerulus from Munch and Galizia 2016's Table 1, as `build_odour` reads it."""
    xml = Path(build_odour.MUNCH).read_text(encoding="utf-8")
    table = xml[xml.index("Overview of receptors, corresponding OSN classes") :][:60_000]
    out = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table, flags=re.DOTALL):
        cells = [
            re.sub(r"<[^>]+>", "", c).strip()
            for c in re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.DOTALL)
        ]
        classes = [c for c in cells if OSN.fullmatch(c)]
        glomeruli = [c for c in cells if build_odour.GLOMERULUS.fullmatch(c)]
        if classes and glomeruli:
            out.setdefault(classes[0], glomeruli[0])
    return out


def digitize() -> pd.DataFrame:
    """Per ORN bar in Fig 2D, its height and its error bar in Hz, from the axis ticks."""
    im = np.asarray(Image.open(FIGURE).convert("RGB").crop(PANEL)).astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    slate = (r < SLATE[0]) & (g < SLATE[1]) & (b < SLATE[2]) & (b > r + BLUE)
    axis = (r < BLACK) & (g < BLACK) & (b < BLACK)
    # The y axis is the tallest black column; its ticks are the short black runs just left of
    # it, TICK_HZ apart from TOP_HZ down, some too faint to find: each found one takes the
    # value its spacing from the top tick says, and a line through them is the calibration.
    x_axis = int(np.argmax(axis.sum(0)))
    on_axis = np.flatnonzero(axis[:, x_axis])
    tick_rows = np.flatnonzero(axis[: on_axis[-1], x_axis - 2 : x_axis].all(1))
    runs = np.split(tick_rows, np.flatnonzero(np.diff(tick_rows) > 1) + 1)
    ticks = np.array([np.mean(run) for run in runs if run.size])
    spacing = np.median(np.diff(ticks)) / round(np.median(np.diff(ticks)) / np.diff(ticks).min())
    values = TOP_HZ - TICK_HZ * np.round((ticks - ticks[0]) / spacing)
    slope, intercept = np.polyfit(ticks, values, 1)
    hz = lambda y: slope * y + intercept  # noqa: E731 - the calibration
    y0 = round(-intercept / slope)  # the 0 Hz row
    # Bars: slate columns in the ORN box, grouped by adjacency; the bar top is read at the
    # bar's edges and the black error bar's top above it at the bar's centre column.
    cols = np.flatnonzero(slate[:y0, X_MIN:].any(0)) + X_MIN
    groups = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
    rows = []
    for grp in groups:
        edges = np.concatenate((grp[:2], grp[-2:]))
        top = min(np.flatnonzero(slate[:y0, x])[0] for x in edges)
        if grp.size < MIN_BAR_PX or top >= y0 - 1:  # text, or a dash of the box's bottom edge
            continue
        whisker = np.flatnonzero(axis[:top, grp[grp.size // 2]])
        sem = hz(whisker[0]) - hz(top) if whisker.size else np.nan
        rows.append((int(grp[0]), hz(top), sem))
    return pd.DataFrame(rows, columns=["x", "hz", "sem_hz"])  # `sem` is a Series method


def main() -> int:
    """Nonzero unless the bars reproduce the paper's mean and range and every class maps."""
    bars = digitize()
    drawn = [name for name in CLASSES if name not in TEXT]
    if len(bars) != len(drawn):
        print(f"{len(bars)} bars found, {len(drawn)} classes named: {bars.hz.round(1).tolist()}")
        return 1
    bars["osn"] = drawn
    bars["source"] = "Dweck and Carlson 2023 Fig 2D " + bars.osn
    text = pd.DataFrame({
        "osn": list(TEXT), "hz": list(TEXT.values()), "sem_hz": np.nan,
        "source": "Dweck and Carlson 2023 text, the range's minimum",
    })  # fmt: skip
    bars = pd.concat([bars, text], ignore_index=True)
    bars["glomerulus"] = bars.osn.map(class_to_glomerulus() | RENAMED)
    bars["type"] = "ORN_" + bars.glomerulus.astype(str)
    c = connectome.load()
    types = set(c.neurons.type.dropna())
    dweck = pd.DataFrame({
        "type": bars.type, "hz": bars.hz.round(2), "sem_hz": bars.sem_hz.round(2), "n": N,
        "source": bars.source,
    })  # fmt: skip
    # Hallem and Carlson 2006's empty-neuron sfr for the ORN types Dweck lacks, one source per row
    hallem = pd.read_parquet(build_odour.operating.ODOUR_TARGETS)
    extra = hallem[~hallem.type.isin(dweck.type) & hallem.in_malecns]
    hallem_rows = pd.DataFrame({
        "type": extra.type, "hz": extra.spontaneous_hz, "sem_hz": np.nan, "n": np.nan,
        "source": "Hallem and Carlson 2006 Table S1 " + extra.receptor + " in ab3A",
    })  # fmt: skip
    table = pd.concat([dweck, hallem_rows], ignore_index=True)
    table["in_malecns"] = table.type.isin(types)
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUT, index=False)
    print(table.to_string(index=False))
    mean, lo, hi = bars.hz.mean(), bars.hz.min(), bars.hz.max()
    print(f"\n{len(bars)} classes digitized: mean {mean:.2f} (paper {MEAN_HZ}), range {lo:.1f} "
          f"to {hi:.1f} (paper {RANGE_HZ[0]} to {RANGE_HZ[1]}), median {bars.hz.median():.1f}"
          )  # fmt: skip
    for glom, want in KAZAMA.items():
        got = table.loc[table.type == f"ORN_{glom}", "hz"]
        read = got.iloc[0] if len(got) else float("nan")
        print(f"  {glom}: {read:.1f} Hz against Kazama and Wilson 2008's {want:.0f}, a check on "
              "the table, not a fit")  # fmt: skip
    calibrated = (
        abs(mean - MEAN_HZ) < TOLERANCE_HZ
        and abs(lo - RANGE_HZ[0]) < TOLERANCE_HZ
        and abs(hi - RANGE_HZ[1]) < TOLERANCE_HZ
    )
    mapped = bars.glomerulus.notna().all() and dweck.type.isin(types).all()
    unmapped = bars.loc[bars.glomerulus.isna() | ~dweck.type.isin(types), "osn"].tolist()
    verdict = "ok" if calibrated and mapped else "DRIFT"
    print(f"{len(dweck)} Dweck rows and {len(hallem_rows)} Hallem rows onto MaleCNS ORN types -> "
          f"{OUT}: {verdict}" + (f", unmapped {unmapped}" if unmapped else ""))  # fmt: skip
    return 0 if calibrated and mapped else 1


if __name__ == "__main__":
    sys.exit(main())
