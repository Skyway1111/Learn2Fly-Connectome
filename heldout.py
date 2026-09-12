"""Four Shiu 2024 assays the fit never saw: heldout.parquet conditions -> predictions per wiring."""

# ruff: noqa: T201 - the printed table is the report

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import connectome
import lif
import reflexes
from lif import Stimulus

TRUTH = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/shiu-2024/heldout.parquet"
DRIVE_HZ = {"screen": 50, "grooming": 150, "ir94e": 100}  # rate of the condition's `types`
REQUIRED_BELOW = 0.8  # Shiu's rule: silencing leaves MN9 at or under 80% of control
HALVED_BELOW = 0.5


def load() -> pd.DataFrame:
    return pd.read_parquet(TRUTH)


def score(c: connectome.Connectome, p: lif.Params, seed: int) -> pd.DataFrame:
    """One row per condition: assay, condition, expected, predicted, value (Hz or a ratio)."""
    sugar = c.select(reflexes.SUGAR)
    sugar_alone: dict[int, float] = {}

    def run(graph: connectome.Connectome, duration: float, *stimuli: Stimulus) -> lif.Spikes:
        return lif.run(graph, p, duration, stimuli=stimuli, seed=seed)

    def mn9_under_sugar(hz: int, readout: np.ndarray) -> float:
        if hz not in sugar_alone:
            sugar_alone[hz] = run(c, 1000, Stimulus(sugar, hz, 200, 800)).rate(readout, 250, 800)
        return sugar_alone[hz]

    rows = []
    for row in load().itertuples():
        types, readout = c.select(list(row.types)), c.select(list(row.readout))
        if row.assay in ("screen", "grooming"):
            s = run(c, 600, Stimulus(types, DRIVE_HZ[row.assay], 100, 600))
            value = s.rate(readout, 100, 600)
            predicted = value > 0
        elif row.assay == "required":
            s = run(c.silenced(types), 1000, Stimulus(sugar, 100, 200, 800))
            value = s.rate(readout, 250, 800) / (mn9_under_sugar(100, readout) or np.nan)
            predicted = value <= REQUIRED_BELOW
        else:  # ir94e: the types fire on top of sugar at the condition's rate
            hz = 20 if "20 Hz" in row.condition else 100
            both = Stimulus(sugar, hz, 200, 800), Stimulus(types, DRIVE_HZ["ir94e"], 200, 800)
            value = run(c, 1000, *both).rate(readout, 250, 800) / (
                mn9_under_sugar(hz, readout) or np.nan
            )
            predicted = value <= HALVED_BELOW
        rows.append((row.assay, row.condition, row.expected, bool(predicted), float(value)))
    return pd.DataFrame(rows, columns=["assay", "condition", "expected", "predicted", "value"])


def summary(df: pd.DataFrame) -> dict[str, float]:
    """Balanced accuracy per assay, plus their mean; the screen is 13 positive of 99."""
    out = {}
    for assay, sub in df.groupby("assay", sort=False):
        hit = sub.predicted == sub.expected
        out[assay] = (hit[sub.expected].mean() + hit[~sub.expected].mean()) / 2
    out["mean"] = float(np.mean(list(out.values())))
    return out


def print_scores(title: str, scores: list[dict[str, float]]) -> None:
    print(f"\n{title}: balanced accuracy per assay")
    print(f"  {'assay':12s}" + "".join(f"{f'seed {i}':>10s}" for i in range(len(scores))))
    for assay in scores[0]:
        print(f"  {assay:12s}" + "".join(f"{s[assay]:10.3f}" for s in scores))


def misses(df: pd.DataFrame) -> str:
    wrong = df[df.predicted != df.expected]
    return ", ".join(f"{r.condition} ({r.value:.2f})" for r in wrong.itertuples())


def main(seeds: int) -> int:
    c = connectome.load()
    dfs = [score(c, reflexes.PARAMS, seed) for seed in range(seeds)]
    print_scores("real wiring at PARAMS", [summary(df) for df in dfs])
    for seed, df in enumerate(dfs):
        print(f"  seed {seed} wrong: {misses(df)}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=1)
    sys.exit(main(ap.parse_args().seeds))
