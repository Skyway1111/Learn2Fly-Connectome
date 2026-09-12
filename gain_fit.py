"""Two independent estimates of the one free number, gain, that must agree within 1.5x.

Anatomical: FlyWire-matched cell types receive more input synapses in MaleCNS; the inverse of
the median ratio is the gain that keeps per-neuron drive at Shiu's calibration. Behavioural:
the interval of gains where reflexes.py passes on every seed. Exit code is nonzero when the
pinned reflexes.GAIN is outside the window or off the anatomical estimate by more than 1.5x.
"""

# ruff: noqa: T201 - the printed estimates are the report

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import connectome
import reflexes

FLYWIRE = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/flywire-v783/"
GAINS = [0.45, 0.47, 0.475, 0.48, 0.485, 0.49, 0.495, 0.50, 0.505, 0.51, 0.55, 0.60]
AGREEMENT = 1.5


def _mean_input_by_type(cell_type: pd.Series, input_synapses: np.ndarray) -> pd.Series:
    return (
        pd.DataFrame({"type": cell_type, "syn": input_synapses}).dropna().groupby("type").syn.mean()
    )


def anatomical_gain(c: connectome.Connectome) -> float:
    """1 / median over matched cell types of MaleCNS / FlyWire mean input synapses per neuron."""
    male = _mean_input_by_type(c.neurons.flywireType, np.bincount(c.post, np.abs(c.weight), c.n))
    edges = pd.read_parquet(
        FLYWIRE + "Connectivity_783.parquet", columns=["Postsynaptic_ID", "Connectivity"]
    )
    inputs = edges.groupby("Postsynaptic_ID").Connectivity.sum()
    ann = pd.read_csv(
        FLYWIRE + "Supplemental_file1_neuron_annotations.tsv",
        sep="\t",
        usecols=["root_id", "cell_type"],
    )
    fly = _mean_input_by_type(ann.cell_type, inputs.reindex(ann.root_id).fillna(0).to_numpy())
    ratio = (male / fly).dropna()
    q1, q3 = ratio.quantile([0.25, 0.75])
    print(
        f"anatomy: {len(ratio):,} matched types, median MaleCNS/FlyWire input synapses "
        f"{ratio.median():.2f} (IQR {q1:.2f}-{q3:.2f}), implied gain {1 / ratio.median():.3f}"
    )
    return 1 / ratio.median()


def behavioural_window(
    c: connectome.Connectome, gains: list[float], seeds: int
) -> tuple[float, float]:
    """Widest run of consecutive gains where every reflex check passes on every seed."""
    passing = []
    for gain in gains:
        results = [reflexes.checks(reflexes.measure(c, gain, s)) for s in range(seeds)]
        failed = sorted({ch.label for seed in results for ch in seed if not ch.ok})
        passing.append(not failed)
        verdict = "passes" if not failed else "fails: " + "; ".join(failed)
        print(f"behaviour: gain {gain:.3f} {verdict}")
    runs, run = [], []
    for gain, ok in zip(gains, passing, strict=True):
        run = [*run, gain] if ok else []
        runs.append(run)
    best = max(runs, key=len)
    return (best[0], best[-1]) if best else (np.nan, np.nan)


def main(seeds: int) -> int:
    c = connectome.load()
    anatomy = anatomical_gain(c)
    lo, hi = behavioural_window(c, GAINS, seeds)
    pinned = reflexes.GAIN
    in_window = lo <= pinned <= hi
    agree = max(pinned / anatomy, anatomy / pinned) <= AGREEMENT
    print(
        f"behaviour: window {lo:.3f}-{hi:.3f}, centre {(lo + hi) / 2:.3f}\n"
        f"pinned gain {pinned}: {'inside' if in_window else 'OUTSIDE'} the window, "
        f"{'within' if agree else 'NOT within'} {AGREEMENT}x of the anatomical {anatomy:.3f}"
    )
    return 0 if in_window and agree else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=3)
    sys.exit(main(ap.parse_args().seeds))
