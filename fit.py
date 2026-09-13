"""Step 5: fit ten global Params to the gate per wiring under one budget, then score held-out."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace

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
    # Shiu's per-synapse strength at 1.0 is GF's modelled unitary EPSP, and the size rule is
    # anchored at GF (lif.SIZE_REF), so gain is GF's and the rule scales the small cells up.
    "gain": (0.2, 2.0, True),
    "inh_ratio": (0.25, 4.0, True),
    "tau_m": (10.0, 40.0, False),
    "tau_s": (2.0, 15.0, False),
    "refractory": (1.0, 5.0, False),
    "refractory_input": ["drop", "accumulate"],
    # Step-5 rules (research/missing-mechanisms.md rows 1, 3, 9); 0, 0 and 1 are the step-3 model.
    "size_power": (0.0, 1.0, False),
    "release": (0.0, 0.9, False),
    "tau_rec": (100.0, 2000.0, True),
    "modulatory": (0.0, 1.0, False),
}
FIT_SEEDS = range(3)  # a trial is the mean objective over these stimulus seeds, so deterministic
STUDY = "loom"  # study name suffix; earlier steps' studies stay in the same DB as the record
# Enqueued as the first trials of a new study, so the search starts from the two models the
# gate has been read at: Shiu's constants at gain 0.8 (the sign-fixed window) and the step-3 fit.
WARM = [
    lif.Params(gain=0.8),
    lif.Params(
        gain=0.9987371670936213, inh_ratio=3.7666673755092797, tau_m=15.093444397508623,
        tau_s=7.322902888724987, refractory=4.895750357510632, refractory_input="accumulate",
    ),
]  # fmt: skip
WIDTH = 32  # candidates per batch, 224 runs in one launch; each run's event slice then holds
# 300k inputs per 1.8 ms block, about 100 spikers per step, above a 2.6 Hz ignited network
WINS_NEEDED = 4  # of 6 validation seeds: the real wiring must beat each fitted null on this many
NEAR_BOUND = 0.02  # of a dimension's range (log range for log dimensions): a fitted value this
# close to a bound is flagged, and a rule at its identity value is read as "not needed"


def suggest(trial: optuna.Trial) -> lif.Params:
    return lif.Params(**{
        k: trial.suggest_categorical(k, v) if isinstance(v, list)
        else trial.suggest_float(k, v[0], v[1], log=v[2])
        for k, v in SPACE.items()
    })  # fmt: skip


def fit(c: connectome.Connectome, name: str, trials: int) -> lif.Params:
    """The best of `trials` TPE trials on `c`, resumed from DB when the study exists."""
    study = optuna.create_study(
        study_name=f"{name} {STUDY}", storage=DB, load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=0, constant_liar=True),
    )  # fmt: skip
    t0 = time.perf_counter()
    todo = max(trials - len(study.trials), 0)
    if not study.trials:
        for p in WARM:
            study.enqueue_trial({k: getattr(p, k) for k in SPACE})
    while len(study.trials) < trials:
        asked = [study.ask() for _ in range(min(WIDTH, trials - len(study.trials)))]
        params = [suggest(t) for t in asked]
        per_seed = [reflexes.measure_many(c, params, seed) for seed in FIT_SEEDS]
        for k, t in enumerate(asked):
            ms = [m[k] for m in per_seed]
            if any(isinstance(m, OverflowError) for m in ms):
                study.tell(t, state=optuna.trial.TrialState.FAIL)
            else:
                study.tell(t, float(np.mean([reflexes.objective(m) for m in ms])))
        best = study.best_value if any(t.value is not None for t in study.trials) else float("nan")
        print(f"{name}: {len(study.trials)} trials, best {best:.4f}", flush=True)
    print(
        f"\n{name}: best objective {study.best_value:.4f} at trial {study.best_trial.number} "
        f"of {len(study.trials)}; {todo} trials ran in {time.perf_counter() - t0:.0f}s"
    )
    return lif.Params(**study.best_params)


def accepted(name: str) -> list[lif.Params]:
    """Every trial of `name`'s study at objective 0: the candidates the gate cannot rank."""
    study = optuna.load_study(study_name=f"{name} {STUDY}", storage=DB)
    return [lif.Params(**t.params) for t in study.trials if t.value == 0]


def _mean_input_by_type(cell_type: pd.Series, input_synapses: np.ndarray) -> pd.Series:
    return (
        pd.DataFrame({"type": cell_type, "syn": input_synapses}).dropna().groupby("type").syn.mean()
    )


def anatomical_gain(c: connectome.Connectome) -> float:
    """1 / median over matched cell types of MaleCNS / FlyWire mean input synapses per neuron."""
    male = _mean_input_by_type(c.neurons.flywireType, c.in_synapses)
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


def near_bounds(p: lif.Params) -> list[str]:
    """Continuous dimensions whose fitted value sits within NEAR_BOUND of its range of a bound."""
    out = []
    for k, v in SPACE.items():
        if isinstance(v, list):
            continue
        lo, hi, log = v
        f = np.log if log else (lambda z: z)
        at = (f(getattr(p, k)) - f(lo)) / (f(hi) - f(lo))
        if at < NEAR_BOUND or at > 1 - NEAR_BOUND:
            out.append(f"{k} at {'low' if at < NEAR_BOUND else 'high'} bound")
    return out


def print_ablation(c: connectome.Connectome, p: lif.Params, seeds: int) -> None:
    """What each rule buys: the checks that change colour when it alone is set to identity."""
    identity = {"size_power": 0.0, "modulatory": 1.0, "release": 0.0}
    variants = [p, *(replace(p, **{k: v}) for k, v in identity.items())]
    ms = [reflexes.measure_many(c, variants, seed) for seed in range(seeds)]

    def red(k: int) -> set[str]:  # checks red on any seed, an overflow counted as one
        return {
            ch.label for seed in ms if not isinstance(seed[k], OverflowError)
            for ch in reflexes.checks(seed[k]) if not ch.ok
        } | {"overflow" for seed in ms if isinstance(seed[k], OverflowError)}  # fmt: skip

    base = red(0)
    print(f"\nreal wiring at PARAMS, red on any of {seeds} seeds: [{'; '.join(sorted(base))}]")
    for k, field in enumerate(identity, 1):
        worse, better = "; ".join(sorted(red(k) - base)), "; ".join(sorted(base - red(k)))
        print(f"  {field} -> {identity[field]}: turns red [{worse}]; turns green [{better}]")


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
        print(f"  {'; '.join(near_bounds(p)) or 'no dial near a bound'}")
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
    fitted_seeds = len(FIT_SEEDS)
    for name in reflexes.NULLS:
        won = [r > n for r, n in zip(means["real"], means[name], strict=True)]
        wins, unseen = sum(won), sum(won[fitted_seeds:])
        print(
            f"verdict, {name}: real wiring beats the fitted null on held-out mean on {wins} of "
            f"{seeds} seeds ({unseen} of {max(seeds - fitted_seeds, 0)} unseen), "
            f"{'claim holds' if wins >= WINS_NEEDED else 'CLAIM FAILS'}"
        )
    print_ablation(c, fitted["real"], seeds)
    pinned = fitted["real"] == reflexes.PARAMS
    print(f"\nreflexes.PARAMS {'is' if pinned else 'IS NOT'} the real wiring's best trial")
    return 0 if pinned else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=600)
    ap.add_argument("--seeds", type=int, default=6)  # FIT_SEEDS first, then the unseen ones
    a = ap.parse_args()
    sys.exit(main(a.trials, a.seeds))
