"""Shiu, Sterne et al. 2022 Fig 3 calcium source data, development types only, as per-fly response
areas: data/shiu-2022/calcium-dev.parquet.

GCaMP6s in neurites, 1 M sucrose, water or bitter on the labellum for frames 20 to 25 (1.2 s frames),
food-deprived 18 to 24 h. Area: the trapezoid over frames 20 to 25 of dF/F less its frame 9 to 18
mean, as the paper's. The withheld set's types (contract.md) are not opened.
"""

# ruff: noqa: T201 - the build report

from __future__ import annotations

import numpy as np
import pandas as pd

from learn2fly import DATA

SRC = f"{DATA}/shiu-2022/source-data/fig3-data1.xlsx"
OUT = f"{DATA}/shiu-2022/calcium-dev.parquet"
DEV = {"Zorro": "20201019_SS67405_Zorro", "Clavicle": "20201014_SS48947_Clavicle", "G2N-1": "20200804_SS47082_G2N-1",
       "Usnea": "20210322_SS37122_Usnea", "Phantom": "20201028_SS68204_Phantom"}  # fmt: skip


def main() -> None:
    rows = []
    for name, sheet in DEV.items():
        d = pd.read_excel(SRC, sheet_name=sheet, header=1)
        d = d[pd.to_numeric(d["Frame"], errors="coerce").notna()].astype({"Frame": int})
        t = pd.to_numeric(d["Time (seconds)"]).to_numpy()
        on, base = ((d.Frame >= 20) & (d.Frame <= 25)).to_numpy(), ((d.Frame >= 9) & (d.Frame <= 18)).to_numpy()
        for c in d.columns[3:]:
            y = pd.to_numeric(d[c], errors="coerce").to_numpy()
            if np.isnan(y).all():
                continue
            fly, taste = str(c).rsplit("_", 1)
            rows.append({"type": name, "line": sheet.split("_")[1], "fly": fly, "taste": taste,
                         "area": float(np.trapezoid(y[on] - np.nanmean(y[base]), t[on]))})  # fmt: skip
    out = pd.DataFrame(rows)
    out.to_parquet(OUT)
    print(out.groupby(["type", "taste"]).area.agg(["count", "mean", "std"]).round(2).to_string())


if __name__ == "__main__":
    main()
