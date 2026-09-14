"""Hallem and Carlson 2006's ORN rates for one odour, per receptor, through the receptor-to-
glomerulus table of DoOR 2.0 onto MaleCNS's ORN types -> operating.ODOUR_TARGETS."""

# ruff: noqa: T201 - the printed table is the gate

from __future__ import annotations

import glob
import re
import sys
from pathlib import Path

import pandas as pd

import connectome
import operating

DOOR = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/hallem-2006/"  # DoOR.data's Or*.csv
MUNCH = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/hallem-2006/munch-2016.xml"  # DoOR 2.0
COLUMN = "Hallem.2006.EN"  # DoOR's column for Hallem and Carlson 2006's empty-neuron screen
ODOUR = "ethyl butyrate"  # the mixture's odour: the fruit ester Inada 2017 and Bhandawat 2007 used
GLOMERULUS = re.compile(r"(D[ACLMP]\d?[a-z]?|V[ACLMP]\d?[a-z]?|V|D|DP1[lm]|DL2[dv]/?[dv]?)")


def receptor_to_glomerulus() -> dict[str, str]:
    """Or -> glomerulus from Munch and Galizia 2016's Table 1, the DoOR 2.0 mapping."""
    xml = Path(MUNCH).read_text(encoding="utf-8")
    table = xml[xml.index("Overview of receptors, corresponding OSN classes") :][:60_000]
    out = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", table, flags=re.S):
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)]
        receptors = [c for c in cells if c.startswith("Or")]
        glomeruli = [c for c in cells if GLOMERULUS.fullmatch(c)]
        if receptors and glomeruli:
            for name in receptors[0].replace(" ", "").split(","):
                if re.fullmatch(r"Or\d+[a-z]", name):
                    out.setdefault(name, glomeruli[0])
    return out


def main() -> int:
    """Nonzero unless every receptor with a Hallem row maps to a glomerulus MaleCNS names."""
    c = connectome.load()
    types = set(c.neurons.type.dropna())
    mapping = receptor_to_glomerulus()
    rows = []
    for path in sorted(glob.glob(DOOR + "Or*.csv")):
        d = pd.read_csv(path, sep=";")
        if COLUMN not in d:
            continue
        receptor = Path(path).stem
        sfr = d.loc[d.Name.str.lower() == "sfr", COLUMN]
        response = d.loc[d.Name == ODOUR, COLUMN]
        glomerulus = mapping.get(receptor)
        rows.append((
            receptor, glomerulus, f"ORN_{glomerulus}" if glomerulus else None,
            float(sfr.iloc[0]) if len(sfr) else None,
            float(response.iloc[0]) if len(response) else None,
        ))  # fmt: skip
    df = pd.DataFrame(rows, columns=["receptor", "glomerulus", "type", "spontaneous_hz", "response_hz"])
    df["in_malecns"] = df.type.isin(types)
    Path(operating.ODOUR_TARGETS).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(operating.ODOUR_TARGETS, index=False)
    print(df.to_string(index=False))
    ok = df.in_malecns.all() and df.response_hz.notna().all() and df.spontaneous_hz.notna().all()
    print(f"{len(df)} receptors with a {COLUMN} row, {df.in_malecns.sum()} onto a MaleCNS ORN type, "
          f"{ODOUR}: {df.response_hz.sum():.0f} spikes/s above {df.spontaneous_hz.sum():.0f} "
          f"spontaneous over the set -> {operating.ODOUR_TARGETS}: {'ok' if ok else 'UNMAPPED'}")  # fmt: skip
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
