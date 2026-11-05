"""Shiu, Sterne et al. 2022 (eLife 79887) behaviour source data as long-form extension counts.

Each workbook column is one genotype or condition, its rows the flies extending the proboscis and
the flies that did not. Lines map to types by the paper's key resources table. Three data headers
differ from that table by digits (SS44877/9 for Phantom's SS43877/9, SS3259x for Fudog's SS3529x,
SS31082 for Usnea and Cleaver's SS31022): read as typos, an assumption recorded in the output.
"""

# ruff: noqa: T201 - the build report

from __future__ import annotations

import re

import pandas as pd

from learn2fly import DATA

SRC = f"{DATA}/shiu-2022/source-data"
OUT = f"{DATA}/shiu-2022/per-counts.parquet"
LINES = {"SS67405": "Zorro", "SS67406": "Zorro", "SS48947": "Clavicle", "SS47082": "G2N-1", "SS56399": "G2N-1",
         "SS50091": "Rattle", "SS37122": "Usnea", "SS48944": "FMIn", "SS48949": "FMIn", "SS68204": "Phantom",
         "SS31320": "Bract", "SS31386": "Bract", "SS31333": "Fdg", "SS46913": "Fdg", "SS47744": "Roundup",
         "SS47745": "Roundup", "SS43877": "Phantom", "SS43879": "Phantom", "SS35290": "Fudog", "SS35291": "Fudog"}  # fmt: skip
TYPOS = {"SS44877": "SS43877", "SS44879": "SS43879", "SS32590": "SS35290", "SS32591": "SS35291"}
# panel -> (manipulation, sucrose mM or None for activation without sucrose, feeding state)
PANELS = {"Figure 1D": ("CsChrimson", None, "unstated"), "Figure 1E": ("GtACR1", 50, "food-deprived 24 h"),
          "Figure 1- Supplement 2B": ("CsChrimson", None, "unstated"), "Figure 1- Supplement 2C": ("GtACR1", 100, "food-deprived 24 h"),
          "Figure 2D": ("CsChrimson", None, "unstated"), "Figure 2E": ("GtACR1", 50, "food-deprived 24 h")}  # fmt: skip


def parse(label: str) -> dict:
    """A column header's line, type, role and, for Fig 4, state and light intensity."""
    s = str(label).replace("SSS", "SS")
    if m := re.match(r"(.+?) (Food-deprived|Fed) Light intensity (\d)", s):
        return {"type": m.group(1), "state": "food-deprived 48 h" if m.group(2) == "Food-deprived" else "fed",
                "light": int(m.group(3)), "role": "experimental", "line": None, "typo": False}  # fmt: skip
    line = next(iter(re.findall(r"SS\d{5}", s)), None)
    typo = line in TYPOS
    line = TYPOS.get(line, line)
    named = re.match(r"([A-Za-z0-9\- ]+?) \(", s)
    kind = LINES.get(line) or (named.group(1).strip() if named else None)
    if ":" in s:  # "Cleaver: SS31082 ∩ Dfd > ..." names its type before the colon
        kind = s.split(":")[0].strip()
    role = "control" if s.endswith("/+") or "Empty" in s else "experimental"
    return {"type": kind, "line": line, "role": role, "state": None, "light": None, "typo": typo}


def main() -> None:
    rows = []
    for book in ("fig1-data1", "fig1-figsupp2-data1", "fig2-data1", "fig4-data1"):
        x = pd.ExcelFile(f"{SRC}/{book}.xlsx")
        for sheet in x.sheet_names:
            df = x.parse(sheet, header=None)
            manip, sucrose, state = PANELS.get(sheet, ("CsChrimson", None, None))
            for col in range(1, df.shape[1]):
                label = df.iat[0, col]
                if pd.isna(label):
                    continue
                info = parse(label)
                rows.append({"book": book, "panel": "Figure 4" if book == "fig4-data1" else sheet, "label": str(label),
                             "manipulation": manip, "sucrose_mM": sucrose, **info,
                             "state": info["state"] or state, "extended": int(df.iat[1, col]), "not_extended": int(df.iat[2, col])})  # fmt: skip
    out = pd.DataFrame(rows)
    out["n"] = out.extended + out.not_extended
    out.to_parquet(OUT, index=False)
    print(f"{len(out)} conditions -> {OUT}; header digits read as typos: {int(out.typo.sum())}")
    print(out.groupby(["panel", "role"]).size().to_string())


if __name__ == "__main__":
    main()
