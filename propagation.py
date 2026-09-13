"""Causal propagation: PARAMS stimulated as Franconville 2018 did, one CX type at a time."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import connectome
import lif
import parallel
import reflexes
from lif import Stimulus

DATA = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/franconville-2018/"
TARGETS = DATA + "propagation.parquet"
# Franconville name -> (MaleCNS types, confidence), resolved through the Rubin lab's crosswalk
# (research/causal-propagation.md "Mapping"); frozen at the prediction commit.
TYPES = {
    "E-PG": (["EPG"], "high"),
    "P-EG": (["PEG"], "high"),
    "P-EN1": (["PEN_a(PEN1)"], "high"),
    "P-EN2": (["PEN_b(PEN2)"], "high"),
    "Delta7": (["Delta7"], "high"),
    "IS-P": (["IbSpsP"], "high"),
    "S-P": (["SpsP"], "high"),
    "GL-N1": (["GLNO"], "high"),
    "PF-LCre": (["PFL1"], "high"),
    "P-F3N2d": (["PFNd"], "high"),
    "P-F3N2v": (["PFNv"], "high"),
    "P-F1N3": (["PFNm_a", "PFNm_b", "PFNp_a", "PFNp_b", "PFNp_c", "PFNp_d", "PFNp_e"], "medium"),
    "L-N3": (["LNOa"], "high"),
    "CreL-N2": (["LCNOp", "LCNOpm"], "low"),
    "GB-Eo": (["ER6"], "high"),
    "L-Ei": (["ER3p_a", "ER3p_b"], "medium"),
    "L-Em": (["ER1_a", "ER1_b"], "low"),
    "AMPG-E": (["EL"], "medium"),
    "WL-L": (["LAL138"], "medium"),
}
PULSES = (1, 5, 10, 20, 30)
HZ, PULSE_MS = 30.0, 2.0  # the LED train
T0_MS = 500.0  # train onset
AFTER_MS = 1500.0  # a run ends this long after its train
READ_MS = 1000.0  # spikes are read from onset to this long after the train
TRAINING_PRE = ("Delta7", "P-EN1")  # these pre types and the self pairs train; the rest is withheld
DRUGS = {"mecamylamine": {"acetylcholine"}, "picrotoxin": {"gaba", "glutamate"}}
SEEDS = 6
# Pinned by `--fit` on the training pairs: spikes a pulse forces per cell, recorded integNorm
# per spike per cell (the self pairs at 20 pulses), predicted integNorm a pair responds above.
SPIKES_PER_PULSE = 1.0
CALCIUM = 0.07152
THRESHOLD = 0.3118
GRID = (1.0, 0.5, 2.0, 3.0, 5.0)  # SPIKES_PER_PULSE candidates; a tie keeps the committed 1
SCORED = 20  # the pulse count the calls, the ranks and the drugs are read at
DOSE = (5, 10)  # pulse counts read against SCORED for the dose response
# Runs per launch: an E-PG train ignites the network on some seeds, 500k spikes in a run, and
# gpu.RECORD_BUDGET splits evenly over a launch, so 64 gives each run the 2M cap.
BATCH = 64
IGNITED_HZ = 0.5  # network Hz over a run's last 500 ms above this: the brain did not come back


def design() -> pd.DataFrame:
    """Every pair Supplementary file 1 tested: pre, post, flies, split and whether both map."""
    lines = pd.read_csv(DATA + "LinesAndTypes.csv")
    name = dict(zip(lines["Type Description"], lines["New Type Name"], strict=True))
    ends = pd.read_csv(DATA + "supp1.csv").Cell_Pair.str.split("-to-", expand=True)
    df = pd.DataFrame({"pre": ends[0].map(name), "post": ends[1].map(name)})
    if df.isna().any().any():
        msg = f"unnamed long names: {sorted(set(ends.to_numpy().ravel()) - set(name))}"
        raise ValueError(msg)
    df = df.replace("\u03947", "Delta7").value_counts().rename("flies").reset_index()
    df["split"] = np.where(
        df.pre == df.post, "self", np.where(df.pre.isin(TRAINING_PRE), "training", "withheld")
    )
    df["mapped"] = df.pre.isin(TYPES) & df.post.isin(TYPES)
    return df.sort_values(["pre", "post"], ignore_index=True)


def cells(c: connectome.Connectome) -> dict[str, np.ndarray]:
    return {name: c.select(types) for name, (types, _) in TYPES.items()}


def onsets(n: int) -> np.ndarray:
    return T0_MS + np.arange(n) * 1000 / HZ


def train_end(n: int) -> float:
    return float(onsets(n)[-1] + PULSE_MS)


def train(idx: np.ndarray, n: int, spikes_per_pulse: float) -> list[Stimulus]:
    """`n` full-field pulses on `idx`, each a PULSE_MS Poisson burst of `spikes_per_pulse`."""
    rate = spikes_per_pulse / PULSE_MS * 1000
    return [Stimulus(idx, rate, t, t + PULSE_MS) for t in onsets(n)]


def respond(spikes: lif.Spikes, idx: np.ndarray, n: int) -> float:
    """Spikes per cell of `idx` from train onset to READ_MS after the train."""
    return spikes.count(idx, T0_MS, train_end(n) + READ_MS) / idx.size


def predict(  # noqa: PLR0913 - the graph, its params and the design's three axes
    c: connectome.Connectome, p: lif.Params, pres: list[str], pulses: tuple[int, ...],
    seeds: list[int], spikes_per_pulse: float = SPIKES_PER_PULSE,
) -> pd.DataFrame:  # fmt: skip
    """Per run (pre type, pulse count, seed): every post type's spikes per cell, network Hz."""
    idx = cells(c)
    plan = [(pre, n, seed) for pre in pres for n in pulses for seed in seeds]
    jobs = [
        lif.Job(c, p, train_end(n) + AFTER_MS, train(idx[pre], n, spikes_per_pulse), seed)
        for pre, n, seed in plan
    ]
    spikes = [s for k in range(0, len(jobs), BATCH) for s in parallel.run_many(jobs[k : k + BATCH])]
    everyone = np.arange(c.n)
    rows = []
    for (pre, n, seed), s in zip(plan, spikes, strict=True):
        end = train_end(n) + AFTER_MS
        if isinstance(s, OverflowError):  # a saturated brain, past a cap: every count is infinite
            rows += [(pre, post, n, seed, np.inf, np.inf) for post in TYPES]
            continue
        net = s.rate(everyone, end - 500, end)
        rows += [(pre, post, n, seed, respond(s, idx[post], n), net) for post in TYPES]
    return pd.DataFrame(rows, columns=["pre", "post", "pulses", "seed", "spikes", "net_hz"])


def matrix(pred: pd.DataFrame) -> pd.DataFrame:
    """Per pair: seed mean and SD of spikes per cell at each pulse count, wide."""
    g = pred.groupby(["pre", "post", "pulses"]).spikes
    wide = pd.concat({"mean": g.mean(), "sd": g.std()}, axis=1)
    return wide.unstack("pulses")  # noqa: PD010 - a reshape, no aggregation to pivot


def ignited(pred: pd.DataFrame) -> pd.Series:
    """Per pre type, the fraction of its runs the network was still above IGNITED_HZ at the end."""
    runs = pred.drop_duplicates(["pre", "pulses", "seed"])
    return (runs.net_hz > IGNITED_HZ).groupby(runs.pre).mean()


def synapse_model(c: connectome.Connectome, pairs: pd.DataFrame) -> pd.Series:
    """The pre type's synapses per post cell for every pair: the anatomical reference model."""
    idx = cells(c)
    return pd.Series(
        [c.synapses(idx[r.pre], idx[r.post]) / idx[r.post].size for r in pairs.itertuples()],
        index=pairs.index,
    )


def balanced_accuracy(call: np.ndarray, truth: np.ndarray) -> float:
    hit = call == truth
    return (hit[truth].mean() + hit[~truth].mean()) / 2


def best_cut(value: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """The cut on `value` with the best balanced accuracy against `truth`; ties take the middle."""
    v = np.unique(value)
    cuts = np.concatenate(([v[0] - 1], (v[1:] + v[:-1]) / 2))
    ba = np.array([balanced_accuracy(value > cut, truth) for cut in cuts])
    tied = np.flatnonzero(ba == ba.max())
    return float(cuts[tied[tied.size // 2]]), float(ba.max())


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(stats.spearmanr(a, b).statistic) if np.unique(a).size > 1 else np.nan


def targets() -> pd.DataFrame | None:
    """The recording, or None before `build_propagation.py` has run."""
    return pd.read_parquet(TARGETS) if Path(TARGETS).exists() else None


def recorded(rec: pd.DataFrame, pulses: int = SCORED) -> pd.DataFrame:
    """The intact recording at one pulse count, indexed by pair."""
    at = rec[(rec.condition == "intact") & (rec.pulses == pulses)]
    return at.set_index(["pre", "post"])[["integNorm", "signif1", "expType", "n"]]


def keyed(pairs: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(pairs[["pre", "post"]])


def excitatory_or_none(rec_at: pd.DataFrame) -> np.ndarray:
    """Pairs the silent-rest model can score: not recorded as significant inhibition."""
    return ~(rec_at.signif1 & (rec_at.integNorm < 0)).to_numpy()


def fit(
    c: connectome.Connectome, p: lif.Params, d: pd.DataFrame, rec: pd.DataFrame, seeds: int
) -> tuple[float, float, float]:
    """SPIKES_PER_PULSE, CALCIUM and THRESHOLD from the training pairs: best balanced accuracy."""
    at = recorded(rec)
    d = d[d.mapped & keyed(d).isin(at.index)]
    self_integ = at.integNorm[keyed(d[d.split == "self"])].median()
    training = d[d.split == "training"]
    truth_all = at.loc[keyed(training)]
    keep = excitatory_or_none(truth_all)
    truth = truth_all.signif1.to_numpy()[keep]
    print(f"\n  fit on {len(training)} training pairs, {keep.sum()} excitatory or none, "
          f"{(d.split == 'self').sum()} self pairs at integNorm {self_integ:.3f}")  # fmt: skip
    print(f"  {'spikes/pulse':>13s}{'calcium':>10s}{'threshold':>11s}{'BA':>7s}{'rho':>7s}")
    best = None
    for spp in GRID:
        pred = predict(c, p, list(TRAINING_PRE), (SCORED,), list(range(seeds)), spp)
        calcium = self_integ / (spp * SCORED)
        value = calcium * pred.groupby(["pre", "post"]).spikes.mean()[keyed(training)].to_numpy()
        cut, ba = best_cut(value[keep], truth)
        rho = spearman(value[keep], truth_all.integNorm.to_numpy()[keep])
        print(f"  {spp:13.1f}{calcium:10.4f}{cut:11.4f}{ba:7.3f}{rho:7.3f}")
        if best is None or (ba, rho) > best[0]:
            best = (ba, rho), (spp, calcium, cut)
    return best[1]


def print_design(d: pd.DataFrame) -> None:
    m = d[d.mapped]
    dropped = sorted((set(d.pre) | set(d.post)) - set(TYPES))
    print(f"design: {len(d)} tested pairs over {d.pre.nunique()} pre and {d.post.nunique()} post "
          f"types; {len(m)} map ({m.split.value_counts().to_dict()}); dropped with {dropped}: "
          f"{(~d.mapped).sum()}")  # fmt: skip
    for name, (types, confidence) in TYPES.items():
        print(f"  {name:8s} {confidence:7s} {', '.join(types)}")


def print_matrix(pred: pd.DataFrame, d: pd.DataFrame) -> None:
    """The committed prediction: spikes per cell at each pulse count, seed mean and SD at 20."""
    mat, lit = matrix(pred), ignited(pred)
    print(f"\n  {'pre':8s}{'post':8s}{'split':9s}" + "".join(f"{n:>8d}" for n in PULSES)
          + f"{'SD at 20':>10s}" + "".join(f"{f'{n}/20':>7s}" for n in DOSE)
          + f"{'pre ignites':>13s}")  # fmt: skip
    for r in d[d.mapped].itertuples():
        m, sd = mat.loc[(r.pre, r.post), "mean"], mat.loc[(r.pre, r.post), ("sd", SCORED)]
        at20 = m[SCORED] or np.nan
        print(f"  {r.pre:8s}{r.post:8s}{r.split:9s}" + "".join(f"{m[n]:8.2f}" for n in PULSES)
              + f"{sd:10.2f}" + "".join(f"{m[n] / at20:7.2f}" for n in DOSE)
              + f"{lit[r.pre]:13.0%}")  # fmt: skip


def print_drugs(mat: pd.DataFrame, drugs: dict[str, pd.DataFrame], d: pd.DataFrame,
                rec: pd.DataFrame | None) -> None:  # fmt: skip
    """Per mapped pair and drug: blocked over intact spikes per cell, and the recording's ratio."""
    got = None
    if rec is not None:
        got = rec[rec.condition.isin(DRUGS)].set_index(["condition", "pre", "post"]).ratio
    print(f"\n  {'pre':8s}{'post':8s}{'intact':>8s}"
          + "".join(f"{drug:>14s}{'recorded':>10s}" for drug in DRUGS))  # fmt: skip
    for r in d[d.mapped].itertuples():
        intact = mat.loc[(r.pre, r.post), ("mean", SCORED)]
        line = f"  {r.pre:8s}{r.post:8s}{intact:8.2f}"
        for drug, m in drugs.items():
            blocked = m.loc[(r.pre, r.post), ("mean", SCORED)]
            line += f"{blocked:7.2f}{blocked / intact if intact else np.nan:7.2f}"
            key = (drug, r.pre, r.post)
            line += f"{got[key]:10.2f}" if got is not None and key in got.index else " " * 10
        print(line)


def evaluate(
    c: connectome.Connectome, p: lif.Params, rec: pd.DataFrame, seeds: int
) -> dict[str, float]:
    """The real-wiring numbers a variant is judged on: the withheld calls, the drugs, ignition."""
    d = design()
    pres = sorted(set(d.pre[d.mapped]))
    pred = predict(c, p, pres, (SCORED,), list(range(seeds)))
    mat, lit = matrix(pred), ignited(pred)
    at = recorded(rec)
    w = d[d.mapped & (d.split == "withheld") & keyed(d).isin(at.index)]
    truth = at.loc[keyed(w)]
    keep = excitatory_or_none(truth)
    value = CALCIUM * mat.loc[keyed(w), ("mean", SCORED)].to_numpy()
    call, sig = value[keep] > THRESHOLD, truth.signif1.to_numpy()[keep]
    is_p = (w.pre == "IS-P").to_numpy()[keep]
    picro = matrix(predict(c.blocked(DRUGS["picrotoxin"]), p, pres, (SCORED,), list(range(seeds))))
    drug_pairs = rec[rec.condition == "picrotoxin"]
    saturated = np.isinf(picro.loc[keyed(drug_pairs), ("mean", SCORED)].to_numpy())
    return {
        "ba": balanced_accuracy(call, sig),
        "rho": spearman(value[keep], truth.integNorm.to_numpy()[keep]),
        "is_p_misses": int((call != sig)[is_p].sum()),
        "picrotoxin_saturated": int(saturated.sum()),
        "ignite_epg": float(lit["E-PG"]),
        "ignite_pen2": float(lit["P-EN2"]),
    }


def print_score(
    d: pd.DataFrame, mat: pd.DataFrame, nulls: dict[str, pd.DataFrame], syn: pd.Series,
    rec: pd.DataFrame,
) -> dict[str, float]:  # fmt: skip
    """Withheld pairs against the recording under every model; balanced accuracy per model."""
    at = recorded(rec)
    d = d[d.mapped & keyed(d).isin(at.index)]
    w = d[d.split == "withheld"]
    truth = at.loc[keyed(w)]
    keep = excitatory_or_none(truth)
    models = {"LIF": CALCIUM * mat.loc[keyed(w), ("mean", SCORED)].to_numpy()} | {
        name: CALCIUM * m.loc[keyed(w), ("mean", SCORED)].to_numpy() for name, m in nulls.items()
    }
    # The synapse-count model's cut is fit on the non-self training pairs like THRESHOLD.
    tr = d[d.split == "training"]
    tr_truth = at.loc[keyed(tr)]
    tr_keep = excitatory_or_none(tr_truth)
    syn_cut, syn_ba = best_cut(
        syn[tr.index].to_numpy()[tr_keep], tr_truth.signif1.to_numpy()[tr_keep]
    )
    cuts = dict.fromkeys(models, THRESHOLD) | {"synapses": syn_cut}
    models["synapses"] = syn[w.index].to_numpy()
    print(f"\n  withheld pairs, {len(w)} with a recording, {keep.sum()} excitatory or none; "
          f"predicted integNorm = {CALCIUM:.4f} x spikes per cell, responds above {THRESHOLD:.4f}; "
          f"synapse cut {syn_cut:.2f} per post cell (training BA {syn_ba:.2f})")  # fmt: skip
    print(f"  {'pre':8s}{'post':8s}{'LIF +- SD':>16s}{'recorded':>10s}{'sig':>5s}{'call':>6s}"
          f"{'syn/cell':>10s}" + "".join(f"{n[:14]:>16s}" for n in nulls))  # fmt: skip
    sd = CALCIUM * mat.loc[keyed(w), ("sd", SCORED)].to_numpy()
    yes = {True: "yes", False: "no"}
    for k, r in enumerate(w.itertuples()):
        t = truth.iloc[k]
        call = models["LIF"][k] > THRESHOLD
        mark = "" if not keep[k] else ("ok" if call == t.signif1 else "MISS")
        print(f"  {r.pre:8s}{r.post:8s}{models['LIF'][k]:9.4f} +-{sd[k]:6.4f}{t.integNorm:10.4f}"
              f"{yes[bool(t.signif1)]:>5s}{yes[bool(call)]:>6s}{models['synapses'][k]:10.2f}"
              + "".join(f"{models[n][k]:16.4f}" for n in nulls) + f"   {mark}")  # fmt: skip
    print(f"\n  {'model':22s}{'balanced accuracy':>19s}{'spearman':>10s}")
    ba = {}
    for name, value in models.items():
        ba[name] = balanced_accuracy(value[keep] > cuts[name], truth.signif1.to_numpy()[keep])
        rho = spearman(value[keep], truth.integNorm.to_numpy()[keep])
        print(f"  {name:22s}{ba[name]:19.3f}{rho:10.3f}")
    print("\n  inhibitory as recorded (predicted sign is + or 0 at silent rest):")
    for k, r in enumerate(w.itertuples()):
        if not keep[k]:
            print(f"  {r.pre:8s}{r.post:8s} recorded {truth.iloc[k].integNorm:8.4f}, predicted "
                  f"{'+' if models['LIF'][k] > 0 else '0'} ({models['LIF'][k]:.4f})")  # fmt: skip
    print_dose(w, mat, rec)
    return ba


def print_dose(w: pd.DataFrame, mat: pd.DataFrame, rec: pd.DataFrame) -> None:
    """Pairs both call responding: the DOSE pulse counts' responses over SCORED's."""
    at = {n: recorded(rec, n).integNorm for n in (*DOSE, SCORED)}
    sig = recorded(rec).signif1
    print(f"\n  dose, pairs both call responding: response at {DOSE} pulses over {SCORED}")
    print(f"  {'pre':8s}{'post':8s}" + "".join(f"{f'LIF {n}/20':>11s}{'rec':>7s}" for n in DOSE))
    for r in w.itertuples():
        key = (r.pre, r.post)
        m = mat.loc[key, "mean"]
        if not (sig[key] and CALCIUM * m[SCORED] > THRESHOLD):
            continue
        line = f"  {r.pre:8s}{r.post:8s}"
        for n in DOSE:
            got = at[n][key] / at[SCORED][key] if key in at[n].index else np.nan
            line += f"{m[n] / m[SCORED]:11.2f}{got:7.2f}"
        print(line)


def main(seeds: int, *, refit: bool) -> int:
    c = connectome.load()
    p = reflexes.PARAMS
    d = design()
    print(f"PARAMS: {p}\npulse counts {PULSES} at {HZ:.0f} Hz, {PULSE_MS:.0f} ms pulses at "
          f"{SPIKES_PER_PULSE} spikes per pulse per cell from {T0_MS:.0f} ms, read to "
          f"{READ_MS:.0f} ms after the train, {seeds} seeds")  # fmt: skip
    print_design(d)
    rec = targets()
    if refit:
        if rec is None:
            print(f"\nno targets at {TARGETS}: nothing to fit")
            return 1
        spp, calcium, cut = fit(c, p, d, rec, seeds)
        # 1%: the cut is a midpoint between f32 GPU spike counts, which jitter run to run
        ok = np.allclose((spp, calcium, cut), (SPIKES_PER_PULSE, CALCIUM, THRESHOLD), rtol=1e-2)
        print(f"\nSPIKES_PER_PULSE, CALCIUM, THRESHOLD = {spp}, {calcium}, {cut}: "
              + ("pinned" if ok else "DRIFT: paste into propagation.py"))  # fmt: skip
        return 0 if ok else 1
    pres = sorted(set(d.pre[d.mapped]))
    pred = predict(c, p, pres, PULSES, list(range(seeds)))
    print_matrix(pred, d)
    real = matrix(pred)
    drugs = {
        drug: matrix(predict(c.blocked(nts), p, pres, (SCORED,), list(range(seeds))))
        for drug, nts in DRUGS.items()
    }
    print_drugs(real, drugs, d, rec)
    if rec is None:
        print(f"\nno targets at {TARGETS}: predictions only")
        return 1
    nulls = {}
    for name, within in reflexes.NULLS.items():
        labels = None if within is None else c.neurons[within]
        nulls[name] = matrix(pd.concat([
            predict(c.rewired(seed, within=labels), p, pres, (SCORED,), [seed])
            for seed in range(seeds)
        ]))  # fmt: skip
    ba = print_score(d, real, nulls, synapse_model(c, d[d.mapped]), rec)
    beats = all(ba["LIF"] > ba[name] for name in ("synapses", "rewired"))
    print(f"\nLIF {'above' if beats else 'NOT above'} the synapse-count model and the mixed null "
          f"on the withheld pairs")  # fmt: skip
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--fit", action="store_true", help="refit the pinned numbers on training")
    a = ap.parse_args()
    sys.exit(main(a.seeds, refit=a.fit))
