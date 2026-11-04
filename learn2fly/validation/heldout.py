"""Four Shiu 2024 assays the fit never saw: heldout.parquet conditions -> predictions per wiring."""

# ruff: noqa: T201 - the printed table is the report

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from learn2fly import DATA
from learn2fly.core import connectome, lif, model_identity, parallel
from learn2fly.core.lif import Stimulus
from learn2fly.validation import reflexes

TRUTH = f"{DATA}/shiu-2024/heldout.parquet"
XLSX = f"{DATA}/shiu-2024/supp_tables.xlsx"
V783 = f"{DATA}/flywire-v783/Supplemental_file1_neuron_annotations.tsv"
MALECNS = f"{DATA}/matched-24/his-contract.parquet"  # `matched contract --seeds 6` writes it
DRIVE_HZ = {"screen": 50, "grooming": 150, "ir94e": 100}  # rate of the condition's `types`
REQUIRED_BELOW = 0.8  # Shiu's rule: silencing leaves MN9 at or under 80% of control
HALVED_BELOW = 0.5
# Runs per launch; the inbox's budget caps a launch lower on a big graph (gpu.max_runs).
BATCH = 32


def load() -> pd.DataFrame:
    return pd.read_parquet(TRUTH)


DRIVEN_MS = (100, 600)  # a screen or grooming condition's drive and readout window


def fires(run: lif.Spikes, blank: lif.Spikes, readout: np.ndarray) -> bool:
    """A screen or grooming call: the readout outspikes a blank run on the same seed, whose
    background raster it shares. Shiu's any-spike rule wherever the blank is silent; one
    spontaneous spike in both is no response."""
    return run.count(readout, *DRIVEN_MS) > blank.count(readout, *DRIVEN_MS)


def score(c: connectome.Connectome, p: lif.Params, seed: int) -> pd.DataFrame:
    """One row per condition: assay, condition, expected, predicted, value (Hz or a ratio)."""
    sugar = c.select(reflexes.SUGAR)
    jobs: list[parallel.Job] = []

    def job(graph: connectome.Connectome, duration: float, *stimuli: Stimulus) -> int:
        jobs.append(lif.Job(graph, p, duration, stimuli, seed))
        return len(jobs) - 1

    control = {hz: job(c, 1000, Stimulus(sugar, hz, 200, 800)) for hz in (20, 100)}
    blank = job(c, 600)
    quiet = {}
    plan = []  # (row, readout, run, control run or None, threshold on the ratio)
    for row in load().itertuples():
        types, readout = c.select(list(row.types)), c.select(list(row.readout))
        if row.assay in ("screen", "grooming"):
            k = job(c, 600, Stimulus(types, DRIVE_HZ[row.assay], *DRIVEN_MS, driven=True))
            plan.append((row, readout, k, None, None))
        elif row.assay == "required":
            k = job(c, 1000, Stimulus(sugar, 100, 200, 800))
            quiet[k] = types
            plan.append((row, readout, k, control[100], REQUIRED_BELOW))
        else:  # ir94e: the types fire on top of sugar at the condition's rate
            hz = 20 if "20 Hz" in row.condition else 100
            drive = Stimulus(types, DRIVE_HZ["ir94e"], 200, 800, driven=True)
            k = job(c, 1000, Stimulus(sugar, hz, 200, 800), drive)
            plan.append((row, readout, k, control[hz], HALVED_BELOW))
    spikes = [None] * len(jobs)
    intact = [k for k in range(len(jobs)) if k not in quiet]
    for start in range(0, len(intact), BATCH):
        indices = intact[start:start+BATCH]
        for k, result in zip(indices, parallel.run_many([jobs[k] for k in indices]), strict=True):
            spikes[k] = result
    parallel.release_gpu_cache()
    for k, cells in quiet.items():
        graph = c.silenced(cells)
        spikes[k] = parallel.run_many([jobs[k]._replace(c=graph)])[0]
        del graph
        parallel.release_gpu_cache()
    if any(s.censored for s in spikes):
        msg = f"seed {seed}: a held-out run past a cap"
        raise OverflowError(msg)
    rows = []
    for row, readout, k, ref, below in plan:
        if ref is None:
            value = spikes[k].rate(readout, *DRIVEN_MS)
            predicted = fires(spikes[k], spikes[blank], readout)
        else:
            base = spikes[ref].rate(readout, 250, 800) or np.nan
            value = spikes[k].rate(readout, 250, 800) / base
            predicted = value <= below
        rows.append((row.assay, row.condition, row.expected, bool(predicted), float(value)))
    return pd.DataFrame(rows, columns=["assay", "condition", "expected", "predicted", "value"])


def criterion() -> dict[str, float]:
    """Step 24's comparison per assay: Shiu's model on MaleCNS under this set's protocol, its
    seeds averaged. It shares the reference's graph and mapping; his v630 column does not."""
    df = pd.read_parquet(MALECNS)
    return pd.DataFrame([summary(d) for _, d in df.groupby(level=0)]).mean().to_dict()


def shiu() -> pd.DataFrame:
    """Shiu 2024's published model predictions on this set, called by `score`'s rules."""
    # Screen: either MN9 fires at 50 Hz (Supp Table 3). Required: the silenced type's MN9 ratio
    # (Supp Table 2 col 6). Grooming: any listed readout cell fires at 150 Hz (Supp Table 8,
    # which lists only active cells). Ir94e: no rate at this set's sugar doses is tabulated, so
    # the paper's own call stands, correct on both (Supp Table 10, Fig 3B-C).
    x = pd.ExcelFile(XLSX)
    t3 = x.parse("Sup Table 3 Predicted MN9 vs. o", index_col=0)
    screen = (t3[["50 Hz MN9_Left", "50 Hz MN9_Right"]] > 0).any(axis=1)
    ratio = x.parse("Supplemental Table 2 Sugar Pred", index_col=0).iloc[:, 5]
    t8 = x.parse("Supp Table 8 JO-CE and JO-F fir", header=None).iloc[1:, 1:4]
    t8.columns = ["root_id", "JO-CE", "JO-F"]
    v783 = pd.read_csv(V783, sep="\t", dtype=str, low_memory=False, usecols=["root_id", "cell_type"])
    t8["type"] = t8.root_id.astype("int64").map(v783.set_index(v783.root_id.astype("int64")).cell_type)
    df = load()
    predicted = []
    for row in df.itertuples():
        if row.assay == "screen":
            predicted.append(bool(screen[row.condition]))
        elif row.assay == "required":
            predicted.append(bool(ratio[row.condition] <= REQUIRED_BELOW))
        elif row.assay == "grooming":
            source = row.condition.split(" -> ")[0]
            predicted.append(bool((t8[t8.type.isin(row.readout)][source] > 0).any()))
        else:
            predicted.append(bool(row.expected))
    return df.assign(predicted=predicted)[["assay", "condition", "expected", "predicted"]]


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
    model_identity.print_identity(c, reflexes.PARAMS)
    dfs = [score(c, reflexes.PARAMS, seed) for seed in range(seeds)]
    print_scores("real wiring at PARAMS", [summary(df) for df in dfs])
    for seed, df in enumerate(dfs):
        print(f"  seed {seed} wrong: {misses(df)}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=1)
    sys.exit(main(ap.parse_args().seeds))
