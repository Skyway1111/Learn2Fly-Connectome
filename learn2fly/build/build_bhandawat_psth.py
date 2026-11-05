"""Bhandawat 2007 Supplementary Figure 2: every ORN and PN PSTH, read from the PDF's own vectors.

Seven glomeruli x 20 odours; each panel holds the mean and both SEM bounds for ORNs (green) and
PNs (magenta), 50 ms bins overlapping by 25 ms, no baseline subtraction (the legend). Axes come
from each panel row's 0 and 200 spikes/s labels and each column's 0, 1, 2 s labels.
"""

# ruff: noqa: T201 - the build report

from __future__ import annotations

import re

import fitz
import numpy as np
import pandas as pd

from learn2fly import DATA

PDF = f"{DATA}/bhandawat-2007/bhandawat2007-supp.pdf"
OUT = f"{DATA}/bhandawat-2007/psth.parquet"
PAGES = range(1, 5)  # Figure S2, parts 1 to 4
# stroke colour -> (cell, line): the means are dark, the SEM bounds their light tints
COLOURS = {(0.8, 0.0, 0.64): ("PN", "mean"), (1.0, 0.5, 0.9): ("PN", "sem"),
           (0.0, 0.6, 0.0): ("ORN", "mean"), (0.25, 1.0, 0.25): ("ORN", "sem")}  # fmt: skip


def _key(colour: tuple) -> tuple:
    return tuple(round(v, 2) for v in colour)


def _points(path: dict) -> np.ndarray:
    """A path's vertices in time order: a SEM band's lower edge is drawn right to left."""
    pts = np.array([(p.x, p.y) for p in [it[1] for it in path["items"] if it[0] == "l"] + [path["items"][-1][2]]])
    return pts[np.argsort(pts[:, 0], kind="stable")]


def panels(page: fitz.Page) -> list[dict]:
    """Each panel's six paths, glomerulus, odour and axis calibration."""
    words = page.get_text("words")
    lines: dict[tuple, list] = {}
    for w in words:  # a text line: its words in reading order, its box
        lines.setdefault((w[5], w[6]), []).append(w)
    text = [(min(w[0] for w in ws), min(w[1] for w in ws), max(w[2] for w in ws), max(w[3] for w in ws),
             " ".join(w[4] for w in sorted(ws, key=lambda w: w[0]))) for ws in lines.values()]  # fmt: skip
    glom = sorted((w[1], words[i + 1][4]) for i, w in enumerate(words[:-1]) if w[4] == "glomerulus")
    traces = [p for p in page.get_drawings() if p.get("color") and _key(p["color"]) in COLOURS and len(p["items"]) > 20]
    bottoms = np.sort(np.unique([round(p["rect"].y1) for p in traces]))
    row_of = dict(zip(bottoms, np.cumsum(np.r_[0, np.diff(bottoms) > 20]), strict=True))  # rows by gaps
    groups: dict[tuple, list] = {}
    for p in traces:
        groups.setdefault((round(p["rect"].x0), row_of[round(p["rect"].y1)]), []).append(p)
    out = []
    for paths in groups.values():
        rect = fitz.Rect(min(p["rect"].x0 for p in paths), min(p["rect"].y0 for p in paths),
                         max(p["rect"].x1 for p in paths), max(p["rect"].y1 for p in paths))  # fmt: skip
        # y: the row's own 0 tick, the nearest at or below the traces' floor, and its 200 tick
        zeros = [(w[1] + w[3]) / 2 for w in words if w[4] == "0" and w[2] < 150]
        y0 = min((y for y in zeros if y > rect.y1 - 15), key=lambda y: abs(y - rect.y1), default=None)
        twos = [(w[1] + w[3]) / 2 for w in words if w[4] == "200" and w[2] < 150]
        y200 = next((y for y in twos if y0 is not None and y0 - 45 < y < y0 - 25), None)
        # x: the block's bottom row's 0 and 2 s labels inside this column
        xt = [(w[4], (w[0] + w[2]) / 2, w[1]) for w in words if w[4] in ("0", "2")
              and rect.x0 - 2 < (w[0] + w[2]) / 2 < rect.x1 + 8 and w[1] > rect.y1]  # fmt: skip
        name = [g for y, g in glom if y < rect.y0]
        if y0 is None or y200 is None or not xt or not name:
            continue
        bottom = min(y for _, _, y in xt)
        x0 = [x for t, x, y in xt if t == "0" and abs(y - bottom) < 3]
        x2 = [x for t, x, y in xt if t == "2" and abs(y - bottom) < 3]
        # the odour: this column's label lines 45 to 65 px over the row's 0 tick
        label = sorted((t for t in text if y0 - 68 < t[1] < y0 - 38 and t[0] > rect.x0 - 25 and t[2] < rect.x1 + 25
                        and "glomerulus" not in t[4] and t[4] not in ("ORNs", "PNs")), key=lambda t: t[1])  # fmt: skip
        words_ = [x for t in label for x in t[4].split() if x != "200"]  # the y axis shares a label's line
        odour = re.sub(r"-\s+", "-", " ".join(words_)).strip()
        if not (x0 and x2 and odour):
            continue
        out.append({"glomerulus": name[-1], "odour": odour, "paths": paths,
                    "x": (x0[0], x2[0]), "y": (y0, y200)})  # fmt: skip
    return out


def main() -> None:
    doc = fitz.open(PDF)
    rows = []
    for i in PAGES:
        for panel in panels(doc[i]):
            (x0, x2), (y0, y200) = panel["x"], panel["y"]
            lines: dict[tuple, list[np.ndarray]] = {}
            for p in panel["paths"]:
                lines.setdefault(COLOURS[_key(p["color"])], []).append(_points(p))
            for cell in ("ORN", "PN"):
                mean = lines.get((cell, "mean"), [])
                sem = sorted(lines.get((cell, "sem"), []), key=lambda a: a[:, 1].mean())
                if len(mean) != 1 or len(sem) != 2:
                    continue
                t = (mean[0][:, 0] - x0) / (x2 - x0) * 2.0
                hz = lambda a: (a[:, 1] - y0) / (y200 - y0) * 200.0  # noqa: E731
                hi, lo = (np.interp(t, (s[:, 0] - x0) / (x2 - x0) * 2.0, hz(s)) for s in sem)
                rows += [(panel["glomerulus"], panel["odour"], cell, a, b, c, d)
                         for a, b, c, d in zip(t, hz(mean[0]), lo, hi, strict=True)]  # fmt: skip
    df = pd.DataFrame(rows, columns=["glomerulus", "odour", "cell", "t_s", "hz", "sem_lo", "sem_hi"])
    df.to_parquet(OUT)
    n = df.groupby(["glomerulus", "odour", "cell"]).size()
    print(f"{len(n)} PSTHs ({df.glomerulus.nunique()} glomeruli, {df.odour.nunique()} odours) -> {OUT}")
    eb = df[df.odour == "ethyl butyrate"]
    early = eb[(eb.t_s >= 0.1) & (eb.t_s < 0.2)].groupby(["glomerulus", "cell"]).hz.mean().unstack().round(1)
    print("ethyl butyrate, mean rate 100 to 200 ms after onset:")
    print(early.to_string())


if __name__ == "__main__":
    main()
