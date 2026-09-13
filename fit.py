"""Step 3: fit six global Params to the gate per wiring under one budget, then score held-out."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import optuna
import pandas as pd

import connectome
import heldout
import lif
import reflexes

DB = "sqlite:///C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/fit.db"
FLYWIRE = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/flywire-v783/"
# Params field -> (low, high, log) or the choices. v_th, v_rest, v_reset, w_syn, delay and dt
# stay at Shiu's values: threshold distance is degenerate with gain, delay is measured biology.
SPACE = {
    "gain": (0.2, 1.0, True),
    "inh_ratio": (0.25, 4.0, True),
    "tau_m": (10.0, 40.0, False),
    "tau_s": (2.0, 15.0, False),
    "refractory": (1.0, 5.0, False),
    "refractory_input": ["drop", "accumulate"],
}
FIT_SEED = 0  # stimulus seed every trial is scored at, so a trial is deterministic
WIDTH = 32  # candidates per batch, 224 runs in one launch; each run's event slice then holds
# 300k inputs per 1.8 ms block, about 100 spikers per step, above a 2.6 Hz ignited network
WINS_NEEDED = 2  # of 3 validation seeds: the real wiring must beat each fitted null on this many


def suggest(trial: optuna.Trial) -> lif.Params:
    return lif.Params(**{
        k: trial.suggest_categorical(k, v) if isinstance(v, list)
        else trial.suggest_float(k, v[0], v[1], log=v[2])
        for k, v in SPACE.items()
    })  # fmt: skip


def fit(c: connectome.Connectome, name: str, trials: int) -> lif.Params:
    """The best of `trials` TPE trials on `c`, resumed from DB when the study exists."""
    study = optuna.create_study(
        study_name=name, storage=DB, load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=0, constant_liar=True),
    )  # fmt: skip
    t0 = time.perf_counter()
    todo = max(trials - len(study.trials), 0)
    while len(study.trials) < trials:
        asked = [study.ask() for _ in range(min(WIDTH, trials - len(study.trials)))]
        measured = reflexes.measure_many(c, [suggest(t) for t in asked], FIT_SEED)
        for t, m in zip(asked, measured, strict=True):
            if isinstance(m, OverflowError):
                study.tell(t, state=optuna.trial.TrialState.FAIL)
            else:
                study.tell(t, reflexes.objective(m))
        best = study.best_value if any(t.value is not None for t in study.trials) else float("nan")
        print(f"{name}: {len(study.trials)} trials, best {best:.4f}", flush=True)
    print(
        f"\n{name}: best objective {study.best_value:.4f} at trial {study.best_trial.number} "
        f"of {len(study.trials)}; {todo} trials ran in {time.perf_counter() - t0:.0f}s"
    )
    return lif.Params(**study.best_params)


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
        sep="\t", dtype=str, low_memory=False, usecols=["root_id", "cell_type"],
    )  # fmt: skip
    fly = _mean_input_by_type(
        ann.cell_type, inputs.reindex(ann.root_id.astype("int64")).fillna(0).to_numpy()
    )
    ratio = (male / fly).dropna()
    q1, q3 = ratio.quantile([0.25, 0.75])
    print(
        f"anatomy: {len(ratio):,} matched types, median MaleCNS/FlyWire input synapses "
        f"{ratio.median():.2f} (IQR {q1:.2f}-{q3:.2f}), implied gain {1 / ratio.median():.3f}"
    )
    return 1 / ratio.median()


def main(trials: int, seeds: int) -> int:
    """Nonzero when the real wiring's best trial is not reflexes.PARAMS."""
    c = connectome.load()
    wirings = {"real": c}
    for name, within in reflexes.NULLS.items():
        wirings[name] = c.rewired(0, within=None if within is None else c.neurons[within])
    fitted = {name: fit(graph, name, trials) for name, graph in wirings.items()}
    print()
    for name, p in fitted.items():
        print(f"{name}: {p}")
    anatomy = anatomical_gain(c)
    print(f"fitted real gain {fitted['real'].gain:.3f} against the anatomical prior {anatomy:.3f}")
    means = {}
    for name, graph in wirings.items():
        p = fitted[name]
        ms = [reflexes.measure(graph, p, seed) for seed in range(seeds)]
        reflexes.print_table(f"{name} wiring at its own fit", [reflexes.checks(m) for m in ms])
        print("  objective per seed: " + ", ".join(f"{reflexes.objective(m):.3f}" for m in ms))
        t0 = time.perf_counter()
        dfs = [heldout.score(graph, p, seed) for seed in range(seeds)]
        scores = [heldout.summary(df) for df in dfs]
        heldout.print_scores(f"{name} wiring at its own fit", scores)
        for seed, df in enumerate(dfs):
            print(f"  seed {seed} wrong: {heldout.misses(df)}")
        print(f"  held-out wall {(time.perf_counter() - t0) / seeds:.0f}s per seed")
        means[name] = [s["mean"] for s in scores]
    print()
    for name in reflexes.NULLS:
        wins = sum(r > n for r, n in zip(means["real"], means[name], strict=True))
        print(
            f"verdict, {name}: real wiring beats the fitted null on held-out mean on {wins} of "
            f"{seeds} seeds, {'claim holds' if wins >= WINS_NEEDED else 'CLAIM FAILS'}"
        )
    pinned = fitted["real"] == reflexes.PARAMS
    print(f"\nreflexes.PARAMS {'is' if pinned else 'IS NOT'} the real wiring's best trial")
    return 0 if pinned else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    sys.exit(main(a.trials, a.seeds))
