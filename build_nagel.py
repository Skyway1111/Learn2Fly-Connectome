"""Nagel, Hong and Wilson 2015 Fig 2f, the charge each ORN-to-PN component carries, digitized."""

# ruff: noqa: T201 - the printed table is the gate

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

import lif

FIGURE = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/papers/nagel-2015/nihms642753f2.jpg"
OUT = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/nagel-2015/charge.parquet"
PANEL = (300, 150, 426, 330)  # Fig 2f's box in the PMC blob, x0, y0, x1, y1
CONDITIONS = ("first spike", "10 Hz", "50 Hz")  # the panel's x positions, left to right
# The panel's ink: curare (leaves the slow, curare-resistant component) in blue, IMI (leaves
# the fast one) in magenta, read as a channel's lead over the others; the axis and the 100%
# dashed line in black or grey. The drug labels sit in the panel's top LABEL_PX rows.
BLUE, MAGENTA = 60, 80  # b over r, and r over g, in the dots' anti-aliased ink
INK = 120  # every channel below: the axis, its ticks, the dashed line
LABEL_PX = 15
MIN_DOT_PX = 12  # a smaller blob is an error bar's end, not a dot
TOLERANCE = 0.02  # of control, a pixel and a half on the panel


def blobs(im: np.ndarray, drug: str, x_axis: int) -> list[tuple[float, float]]:
    """Centroids (x, y) of the panel's dots of one drug's colour, left to right."""
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    mask = (b > r + BLUE) & (b > g) if drug == "curare" else (r > g + MAGENTA) & (r > b)
    mask[:LABEL_PX] = False
    mask[:, : x_axis + 1] = False
    labels, count = ndimage.label(mask)
    dots = [
        ndimage.center_of_mass(mask, labels, k)
        for k in range(1, count + 1)
        if (labels == k).sum() >= MIN_DOT_PX
    ]
    return sorted(((x, y) for y, x in dots), key=lambda d: d[0])


def digitize() -> pd.DataFrame:
    """Per drug and condition, the charge remaining as a fraction of control, from Fig 2f."""
    im = np.asarray(Image.open(FIGURE).convert("RGB").crop(PANEL)).astype(int)
    ink = (im < INK).all(2)
    # The y axis is the tallest ink column; 0% is its bottom and 100% the dashed line, the
    # row right of the axis with the most ink that is not the axis's own row.
    x_axis = int(np.argmax(ink.sum(0)))
    y0 = int(np.flatnonzero(ink[:, x_axis])[-1])
    rows = ink[:, x_axis + 3 :].sum(1)
    rows[y0 - 2 :] = 0
    y100 = int(np.argmax(rows))
    pct = lambda y: 100 * (y0 - y) / (y0 - y100)  # noqa: E731 - the calibration
    out = []
    for drug in ("curare", "IMI"):
        dots = blobs(im, drug, x_axis)
        if len(dots) != len(CONDITIONS):
            msg = f"{drug}: {len(dots)} dots found, {len(CONDITIONS)} conditions"
            raise ValueError(msg)
        out += [(drug, cond, pct(y) / 100) for cond, (_, y) in zip(CONDITIONS, dots, strict=True)]
    return pd.DataFrame(out, columns=["drug", "condition", "remaining"])


def main() -> int:
    """Nonzero unless the slow component's first-spike charge share matches lif's pin."""
    df = digitize()
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    wide = df.pivot_table(index="condition", columns="drug", values="remaining", sort=False)
    print(wide.round(3).to_string())
    q = float(df.query("drug == 'curare' and condition == 'first spike'").remaining.iloc[0])
    print(f"\nthe curare-resistant, slow component carries {q:.3f} of a first spike's charge "
          f"(lif.ORN_SLOW_CHARGE {lif.ORN_SLOW_CHARGE}); IMI's remainder exceeds control at "
          "the first spike, the partial agonist's own current, so the curare read is the "
          "split")  # fmt: skip
    ok = abs(q - lif.ORN_SLOW_CHARGE) < TOLERANCE
    print(f"-> {OUT}: {'ok' if ok else 'DRIFT'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
