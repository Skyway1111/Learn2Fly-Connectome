"""The route audit: recurrent excitatory loops ranked by their weight, each with its paper."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from learn2fly.core import connectome, lif, model_identity

MIN_SYNAPSES = 200  # within-group excitatory synapses per cell a row must carry to be listed
MIN_CELLS = 4  # a group of two or three is a reciprocal pair, not a population loop
# The licence or open question per group (to-do.md 9f): a route decision with its recording and
# `ROUTES` row, or what would close the row; PREFIXES cover a family's types.
CX = ("central-complex columnar loop: Turner-Evans 2017's P-EN activity and Seelig and Jayaraman "
      "2015's resting bump held by Delta7; open, the resting bump as the target")  # fmt: skip
OPTIC = "optic lobe: step 11's graded units, which may make the row moot; open"
LICENCES = {
    "lLN1_bc": ("eLN: Yaksi and Wilson 2010, eLN-to-PN electrical and eLN-to-iLN cholinergic; "
                "Huang 2010, eLN-to-eLN reciprocal, mechanism unstated. ROUTES zeroes both "
                "cholinergic limbs; open, a paired eLN-eLN recording for the constant"),
    "ALLN": "as lLN1_bc; the GABA and glutamate LNs' routes are the fast conductance",
    "Kenyon_Cell": "Manoim 2022: no nicotinic receptor on KC axons; ROUTES zero (9a)",
    "CX": CX,
    "FR1": "open: no recording of FR1's within-type transmission",
    "cb_intrinsic": "the class pools every central type below; read the type rows",
}  # fmt: skip
TERMINAL = "a sensory terminal (lif.terminals): its own inputs never fire it, so the loop is moot"
PREFIXES = {
    "KC": "Manoim 2022: no nicotinic receptor on KC axons; ROUTES zero (9a)",
    "ORN_": TERMINAL, "TRN_": TERMINAL, "SN": TERMINAL, "BM": TERMINAL, "JO": TERMINAL,
    "PFN": CX, "vDelta": CX, "hDelta": CX, "PEN": CX, "EPG": CX, "FC": CX, "FS": CX, "PFL": CX,
    "PFR": CX, "FB": CX, "ER": CX, "Delta7": CX, "IbSpsP": CX, "SpsP": CX,
    "C3": OPTIC, "C2": OPTIC, "Mi": OPTIC, "Tm": OPTIC, "Lawf": OPTIC, "T4": OPTIC, "T5": OPTIC,
    "Dm": OPTIC, "Pm": OPTIC, "L": OPTIC, "R": OPTIC,
}  # fmt: skip


def licence(group: str) -> str:
    if group in LICENCES:
        return LICENCES[group]
    return next((text for prefix, text in PREFIXES.items() if group.startswith(prefix)), "open")


def loops(c: connectome.Connectome, by: str = "type") -> pd.DataFrame:
    """Per group of `by`: cells, within-group excitatory synapses per cell, share, R, product."""
    # A class label falls back to the superclass; the product ranks, the loop's weight.
    labels = c.neurons[by]
    if by == "class":
        labels = labels.fillna(c.neurons.superclass)
    codes, names = pd.factorize(labels)
    pre, post = c.pre, c.post
    exc = c.weight > 0
    same = exc & (codes[pre] >= 0) & (codes[pre] == codes[post])
    within = np.bincount(codes[post[same]], np.abs(c.weight[same]), names.size)
    onto = codes[post[exc]]
    total = np.bincount(onto[onto >= 0], np.abs(c.weight[exc])[onto >= 0], names.size)
    cells = np.bincount(codes[codes >= 0], minlength=names.size)
    r = pd.Series(lif.resistance(c)).groupby(codes).median()
    df = pd.DataFrame({
        "group": names, "cells": cells, "syn_per_cell": within / np.maximum(cells, 1),
        "share": within / np.maximum(total, 1), "r_gohm": r.reindex(range(names.size)).to_numpy(),
    })  # fmt: skip
    df["product"] = df.syn_per_cell * df.r_gohm
    df["licence"] = df.group.map(licence)
    return df.sort_values("product", ascending=False, ignore_index=True)


def print_loops(c: connectome.Connectome, by: str) -> pd.DataFrame:
    df = loops(c, by)
    listed = df[(df.syn_per_cell >= MIN_SYNAPSES) & (df.cells >= MIN_CELLS)]
    pairs = int(((df.syn_per_cell >= MIN_SYNAPSES) & (df.cells < MIN_CELLS)).sum())
    print(f"\nrecurrent excitatory loops by {by}, rows above {MIN_SYNAPSES} within-group excitatory "
          f"synapses per cell and {MIN_CELLS} cells ({pairs} reciprocal pairs and triplets left "
          f"out), ranked by synapses per cell x the rule's median resistance")  # fmt: skip
    print(f"  {'group':14s}{'cells':>7s}{'syn/cell':>10s}{'share':>7s}{'R GOhm':>8s}"
          f"{'GOhm.syn':>10s}  licence")  # fmt: skip
    for r in listed.itertuples():
        print(f"  {r.group:14s}{r.cells:7d}{r.syn_per_cell:10.0f}{r.share:7.2f}{r.r_gohm:8.2f}"
              f"{r.product:10.0f}  {r.licence}")  # fmt: skip
    return df


def main() -> int:
    c = connectome.load()
    model_identity.print_identity(c, lif.Params(gain=lif.NETWORK_GAIN))
    for by in ("type", "class"):
        print_loops(c, by)
    return 0


if __name__ == "__main__":
    sys.exit(main())
