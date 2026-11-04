"""Causal propagation: PARAMS stimulated as Franconville 2018 did, one CX type at a time."""

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the design, the prediction, the drugs and the score share the Franconville mapping

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

from learn2fly import DATA
from learn2fly.core import connectome, lif, model_identity, parallel
from learn2fly.core.lif import Stimulus
from learn2fly.validation import reflexes

DATA = f"{DATA}/franconville-2018/"
TARGETS = DATA + "propagation.parquet"
# Franconville name -> (MaleCNS types, confidence), resolved through the Rubin lab's crosswalk
# (research/validation/propagation-protocol.md "Mapping"); frozen at the prediction commit.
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
    "P-F1N3": (
        ["PFNm_a", "PFNm_b", "PFNp_a", "PFNp_b", "PFNp_c", "PFNp_d", "PFNp_e"],
        "medium",
    ),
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
TRAINING_PRE = (
    "Delta7",
    "P-EN1",
)  # these pre types and the self pairs train; the rest is withheld
# The GABA-B share of GABAergic inhibition, Inada 2017 Fig 5C: picrotoxin leaves 0.6 of APL's
# effect and picrotoxin plus CGP54626 0.3. A drug is the fraction of each transmitter it leaves.
PTX_LEFT, PTX_CGP_LEFT = 0.6, 0.3
GABA_B_SHARE = (PTX_LEFT - PTX_CGP_LEFT) / (1 - PTX_CGP_LEFT)
DRUGS = {
    "mecamylamine": {"acetylcholine": 0.0},
    "picrotoxin": {"gaba": GABA_B_SHARE, "glutamate": 0.0},
}
DELETION = {"gaba": 0.0, "glutamate": 0.0}  # the stability stress test, never a drug
DRUG_PULSES = 30  # the recorded drug runs
SEEDS = 6
# Pinned by `--fit`: spikes per pulse (stays 1, SWEEP reported), the saturating readout
# A s / (s + s_half) fit on the self pairs' dose curves, the threshold fit on the training pairs.
SPIKES_PER_PULSE = 1.0
SATURATION = (2.8559, 21.8742)
THRESHOLD = 0.4557
SWEEP = (0.5, 1.0, 2.0, 4.0)
SCORED = 20  # the pulse count the calls and the ranks are read at
DOSE = (5, 10)  # pulse counts read against SCORED for the dose response
# Retained runs before reduction; the device inbox may split these into smaller launches.
BATCH = 4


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
        df.pre == df.post,
        "self",
        np.where(df.pre.isin(TRAINING_PRE), "training", "withheld"),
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
    # An optogenetic drive on central cells: they keep their threshold and refractory period.
    rate = spikes_per_pulse / PULSE_MS * 1000
    return [Stimulus(idx, rate, t, t + PULSE_MS, driven=True) for t in onsets(n)]


def respond(spikes: lif.Spikes, idx: np.ndarray, n: int) -> float:
    """Spikes per cell of `idx` from onset to READ_MS after the train, above its baseline."""
    window = train_end(n) + READ_MS - T0_MS
    baseline = spikes.count(idx, 0.0, T0_MS) / idx.size * (window / T0_MS)
    return spikes.count(idx, T0_MS, train_end(n) + READ_MS) / idx.size - baseline


def predict(  # noqa: PLR0913 - the graph, its params and the design's three axes
    c: connectome.Connectome, p: lif.Params, pres: list[str], pulses: tuple[int, ...],
    seeds: list[int], spikes_per_pulse: float = SPIKES_PER_PULSE,
) -> pd.DataFrame:  # fmt: skip
    """Per run (pre type, pulse count, seed): every post type's spikes per cell, network Hz."""
    model_identity.print_identity(c, p)
    parallel.release_gpu_cache()
    # A censored run's counts are read to its cap and flagged; its network rate is over the
    # 500 ms before the cap.
    idx = cells(c)
    plan = [(pre, n, seed) for pre in pres for n in pulses for seed in seeds]
    jobs = [
        lif.Job(c, p, train_end(n) + AFTER_MS, train(idx[pre], n, spikes_per_pulse), seed)
        for pre, n, seed in plan
    ]
    everyone = np.flatnonzero(~c.neurons["class"].eq("boundary"))
    rows = []
    for k in range(0, len(jobs), BATCH):
        spikes = parallel.run_many(jobs[k : k + BATCH])
        for (pre, n, seed), s in zip(plan[k : k + BATCH], spikes, strict=True):
            end = float(s.t_ms.max()) if s.censored and s.t_ms.size else train_end(n) + AFTER_MS
            net = s.rate(everyone, end - 500, end)
            rows += [(pre, post, n, seed, respond(s, idx[post], n), net, s.censored) for post in TYPES]
        del spikes, s
        parallel.release_gpu_cache()
    return pd.DataFrame(
        rows, columns=["pre", "post", "pulses", "seed", "spikes", "net_hz", "censored"]
    )


def matrix(pred: pd.DataFrame) -> pd.DataFrame:
    """Per pair and pulse count: seed mean and SD of spikes per cell, and any seed censored."""
    g = pred.groupby(["pre", "post", "pulses"])
    wide = pd.concat(
        {"mean": g.spikes.mean(), "sd": g.spikes.std(), "censored": g.censored.any()},
        axis=1,
    )
    return wide.unstack("pulses")  # noqa: PD010 - a reshape, no aggregation to pivot


def ignited(pred: pd.DataFrame) -> pd.Series:
    """Per pre type, the fraction of runs ignited at the end (reflexes.IGNITED_HZ) or censored."""
    runs = pred.drop_duplicates(["pre", "pulses", "seed"])
    return ((runs.net_hz > reflexes.IGNITED_HZ) | runs.censored).groupby(runs.pre).mean()


def readout(spikes: np.ndarray, saturation: tuple = SATURATION) -> np.ndarray:
    """Predicted integNorm from spikes per cell, odd in the sign."""
    # A censored run's count is a lower bound: the caller carries the flag and prints `> x`.
    a, half = saturation
    s = np.asarray(spikes, float)
    return a * s / (np.abs(s) + half)


def cell(value: float, censored: bool, width: int, decimals: int = 2) -> str:  # noqa: FBT001 - a flag
    """A table cell: the number, or `> number` when the run was censored at that count."""
    text = f"{value:.{decimals}f}"
    return (f"> {text}" if censored else text).rjust(width)


def synapse_model(c: connectome.Connectome, pairs: pd.DataFrame) -> pd.Series:
    """The pre type's synapses per post cell for every pair: the anatomical reference model."""
    idx = cells(c)
    return pd.Series(
        [c.synapses(idx[r.pre], idx[r.post]) / idx[r.post].size for r in pairs.itertuples()],
        index=pairs.index,
    )


def synapse_cut(syn: pd.Series, d: pd.DataFrame, at: pd.DataFrame) -> tuple[float, float]:
    """The synapse-count model's cut and training BA, fit on the training pairs like THRESHOLD."""
    tr = d[d.mapped & (d.split == "training") & keyed(d).isin(at.index)]
    truth = at.loc[keyed(tr)]
    keep = excitatory_or_none(truth)
    return best_cut(syn[tr.index].to_numpy()[keep], truth.signif1.to_numpy()[keep])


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


def saturation_fit(
    mat: pd.DataFrame, pairs: pd.DataFrame, rec: pd.DataFrame
) -> tuple[tuple[float, float], float, int]:
    """(A, s_half) of A s / (s + s_half) on the self pairs at every pulse count, its R2, points."""
    s, y = [], []
    for n in PULSES:
        at = recorded(rec, n).integNorm
        for key in keyed(pairs):
            if key in at.index and not mat.loc[key, ("censored", n)]:
                s.append(mat.loc[key, ("mean", n)])
                y.append(at[key])
    s, y = np.array(s), np.array(y)
    (a, half), _ = optimize.curve_fit(
        lambda s, a, h: a * s / (s + h),
        s,
        y,
        p0=(y.max(), np.median(s)),
        bounds=(0, np.inf),
    )
    r2 = 1 - ((y - readout(s, saturation=(a, half))) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return (float(a), float(half)), float(r2), s.size


def fit(
    c: connectome.Connectome,
    p: lif.Params,
    d: pd.DataFrame,
    rec: pd.DataFrame,
    seeds: int,
) -> tuple[tuple[float, float], float]:
    """SATURATION on the self pairs and THRESHOLD on the training pairs, SWEEP printed beside."""
    at = recorded(rec)
    d = d[d.mapped & keyed(d).isin(at.index)]
    selves, training = d[d.split == "self"], d[d.split == "training"]
    truth_all = at.loc[keyed(training)]
    keep = excitatory_or_none(truth_all)
    truth = truth_all.signif1.to_numpy()[keep]
    print(f"\n  saturation on {len(selves)} self pairs at {PULSES} pulses, threshold on "
          f"{len(training)} training pairs, {keep.sum()} excitatory or none")  # fmt: skip
    print(f"  {'spikes/pulse':>13s}{'A':>8s}{'s_half':>8s}{'R2':>7s}{'points':>7s}"
          f"{'threshold':>11s}{'BA':>7s}{'rho':>7s}")  # fmt: skip
    pinned = None
    pres = sorted(set(selves.pre) | set(TRAINING_PRE))
    for spp in SWEEP:
        mat = matrix(predict(c, p, pres, PULSES, list(range(seeds)), spp))
        sat, r2, points = saturation_fit(mat, selves, rec)
        value = readout(mat.loc[keyed(training), ("mean", SCORED)].to_numpy(), sat)
        cut, ba = best_cut(value[keep], truth)
        rho = spearman(value[keep], truth_all.integNorm.to_numpy()[keep])
        print(f"  {spp:13.1f}{sat[0]:8.4f}{sat[1]:8.4f}{r2:7.3f}{points:7d}{cut:11.4f}{ba:7.3f}"
              f"{rho:7.3f}")  # fmt: skip
        if spp == SPIKES_PER_PULSE:
            pinned = sat, cut
    return pinned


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
    print(f"\n  {'pre':8s}{'post':8s}{'split':9s}" + "".join(f"{n:>9d}" for n in PULSES)
          + f"{'SD at 20':>10s}" + "".join(f"{f'{n}/20':>8s}" for n in DOSE)
          + f"{'pre ignites':>13s}")  # fmt: skip
    for r in d[d.mapped].itertuples():
        m, cen = mat.loc[(r.pre, r.post), "mean"], mat.loc[(r.pre, r.post), "censored"]
        sd = mat.loc[(r.pre, r.post), ("sd", SCORED)]
        at20 = m[SCORED] or np.nan
        print(f"  {r.pre:8s}{r.post:8s}{r.split:9s}"
              + "".join(cell(m[n], cen[n], 9) for n in PULSES) + f"{sd:10.2f}"
              + "".join(cell(m[n] / at20, cen[n] and not cen[SCORED], 8) for n in DOSE)
              + f"{lit[r.pre]:13.0%}")  # fmt: skip


def print_drugs(
    mat: pd.DataFrame, drugs: dict[str, pd.DataFrame], deletion: pd.DataFrame, d: pd.DataFrame,
    rec: pd.DataFrame | None,
) -> None:  # fmt: skip
    """Per pair and drug at DRUG_PULSES: blocked over intact, the recording; the deletion row."""
    got = None
    if rec is not None:
        got = rec[rec.condition.isin(DRUGS)].set_index(["condition", "pre", "post"]).ratio
    print(f"\n  at {DRUG_PULSES} pulses, kept: "
          + "; ".join(f"{drug} {fr}" for drug, fr in DRUGS.items()))  # fmt: skip
    print(f"  {'pre':8s}{'post':8s}{'intact':>9s}"
          + "".join(f"{drug:>16s}{'recorded':>10s}" for drug in DRUGS))  # fmt: skip
    for r in d[d.mapped].itertuples():
        key = (r.pre, r.post)
        intact, icen = (
            mat.loc[key, ("mean", DRUG_PULSES)],
            mat.loc[key, ("censored", DRUG_PULSES)],
        )
        line = f"  {r.pre:8s}{r.post:8s}{cell(intact, icen, 9)}"
        for drug, m in drugs.items():
            blocked, bcen = (
                m.loc[key, ("mean", DRUG_PULSES)],
                m.loc[key, ("censored", DRUG_PULSES)],
            )
            ratio = blocked / intact if intact and not icen else np.nan
            line += cell(blocked, bcen, 8) + cell(ratio, bcen and not np.isnan(ratio), 8)
            known = got is not None and (drug, *key) in got.index
            line += f"{got[(drug, *key)]:10.2f}" if known else " " * 10
        print(line)
    runs = deletion.drop_duplicates(["pre", "pulses", "seed"])
    per_pre = runs.censored.groupby(runs.pre).mean()
    print(f"\n  deletion of every GABA and glutamate edge at {DRUG_PULSES} pulses, the stability "
          f"stress test: runs censored per pre type "
          + ", ".join(f"{pre} {frac:.0%}" for pre, frac in per_pre.items() if frac)
          + (" and none elsewhere" if (per_pre == 0).any() else ""))  # fmt: skip


def evaluate(
    c: connectome.Connectome, p: lif.Params, rec: pd.DataFrame, seeds: int | range
) -> dict[str, float]:
    """The real-wiring numbers a variant is judged on: the withheld calls, the drugs, ignition."""
    seeds = list(range(seeds) if isinstance(seeds, int) else seeds)
    d = design()
    pres = sorted(set(d.pre[d.mapped]))
    pred = predict(c, p, pres, (SCORED, DRUG_PULSES), seeds)
    mat, lit = matrix(pred), ignited(pred)
    at = recorded(rec)
    w = d[d.mapped & (d.split == "withheld") & keyed(d).isin(at.index)]
    truth = at.loc[keyed(w)]
    keep = excitatory_or_none(truth)
    value = readout(mat.loc[keyed(w), ("mean", SCORED)].to_numpy())
    call, sig = value[keep] > THRESHOLD, truth.signif1.to_numpy()[keep]
    is_p = (w.pre == "IS-P").to_numpy()[keep]
    syn = synapse_model(c, d[d.mapped])
    syn_cut, _ = synapse_cut(syn, d, at)
    syn_w = syn[w.index].to_numpy()[keep]
    drug_pairs = rec[rec.condition == "picrotoxin"]
    picro = matrix(predict(c.blocked(DRUGS["picrotoxin"]), p, sorted(set(drug_pairs.pre)), (DRUG_PULSES,), seeds))
    censored = picro.loc[keyed(drug_pairs), ("censored", DRUG_PULSES)].to_numpy()
    return {
        "ba": balanced_accuracy(call, sig),
        "rho": spearman(value[keep], truth.integNorm.to_numpy()[keep]),
        "syn_ba": balanced_accuracy(syn_w > syn_cut, sig),
        "syn_rho": spearman(syn_w, truth.integNorm.to_numpy()[keep]),
        "is_p_misses": int((call != sig)[is_p].sum()),
        "picrotoxin_censored": int(censored.sum()),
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
    predicted = lambda m: readout(m.loc[keyed(w), ("mean", SCORED)].to_numpy())  # noqa: E731 - a local alias
    flagged = lambda m: m.loc[keyed(w), ("censored", SCORED)].to_numpy()  # noqa: E731 - a local alias
    models = {"LIF": predicted(mat)} | {name: predicted(m) for name, m in nulls.items()}
    flags = {"LIF": flagged(mat)} | {name: flagged(m) for name, m in nulls.items()}
    syn_cut, syn_ba = synapse_cut(syn, d, at)
    cuts = dict.fromkeys(models, THRESHOLD) | {"synapses": syn_cut}
    models["synapses"] = syn[w.index].to_numpy()
    a, half = SATURATION
    print(f"\n  withheld pairs, {len(w)} with a recording, {keep.sum()} excitatory or none; "
          f"predicted integNorm = {a:.3f} s / (s + {half:.2f}) over s spikes per cell, responds "
          f"above {THRESHOLD:.4f}; synapse cut {syn_cut:.2f} per post cell (training BA "
          f"{syn_ba:.2f})")  # fmt: skip
    print(f"  {'pre':8s}{'post':8s}{'LIF +- SD':>16s}{'recorded':>10s}{'sig':>5s}{'call':>6s}"
          f"{'syn/cell':>10s}" + "".join(f"{n[:14]:>16s}" for n in nulls))  # fmt: skip
    sd = readout(mat.loc[keyed(w), ("sd", SCORED)].to_numpy())
    yes = {True: "yes", False: "no"}
    for k, r in enumerate(w.itertuples()):
        t = truth.iloc[k]
        call = models["LIF"][k] > THRESHOLD
        mark = "" if not keep[k] else ("ok" if call == t.signif1 else "MISS")
        lif_cell = f"{models['LIF'][k]:9.4f} +-{sd[k]:6.4f}"
        if flags["LIF"][k]:  # a censored run: the count to its cap, a lower bound
            lif_cell = cell(models["LIF"][k], True, 16, 4)  # noqa: FBT003 - the flag
        print(f"  {r.pre:8s}{r.post:8s}{lif_cell}{t.integNorm:10.4f}"
              f"{yes[bool(t.signif1)]:>5s}{yes[bool(call)]:>6s}{models['synapses'][k]:10.2f}"
              + "".join(cell(models[n][k], flags[n][k], 16, 4) for n in nulls)
              + f"   {mark}")  # fmt: skip
    print(f"\n  {'model':22s}{'balanced accuracy':>19s}{'spearman':>10s}")
    ba = {}
    for name, value in models.items():
        ba[name] = balanced_accuracy(value[keep] > cuts[name], truth.signif1.to_numpy()[keep])
        rho = spearman(value[keep], truth.integNorm.to_numpy()[keep])
        print(f"  {name:22s}{ba[name]:19.3f}{rho:10.3f}")
    print("\n  inhibitory as recorded, and GL-N1 to L-Ei: suppression from the baseline reads "
          f"negative; ok when the predicted sign matches beyond {THRESHOLD:.4f}")  # fmt: skip
    for k, r in enumerate(w.itertuples()):
        if not keep[k] or (r.pre, r.post) == ("GL-N1", "L-Ei"):
            got, want = models["LIF"][k], truth.iloc[k].integNorm
            ok = "ok" if np.sign(got) == np.sign(want) and abs(got) > THRESHOLD else "MISS"
            print(f"  {r.pre:8s}{r.post:8s} recorded {want:8.4f}, predicted {got:8.4f}   {ok}")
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
        m, cen = mat.loc[key, "mean"], mat.loc[key, "censored"]
        if not (sig[key] and readout(m[SCORED]) > THRESHOLD):
            continue
        line = f"  {r.pre:8s}{r.post:8s}"
        for n in DOSE:
            got = at[n][key] / at[SCORED][key] if key in at[n].index else np.nan
            ratio = m[n] / m[SCORED] if not cen[SCORED] else np.nan
            line += cell(ratio, cen[n] and not cen[SCORED], 11) + f"{got:7.2f}"
        print(line)


def main(seeds: int, *, refit: bool) -> int:
    c = connectome.load()
    p = reflexes.PARAMS
    model_identity.print_identity(c, p)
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
        sat, cut = fit(c, p, d, rec, seeds)
        # 1%: the cut is a midpoint between f32 GPU spike counts, which jitter run to run
        ok = np.allclose((*sat, cut), (*SATURATION, THRESHOLD), rtol=1e-2)
        print(f"\nSATURATION, THRESHOLD = ({sat[0]:.4f}, {sat[1]:.4f}), {cut:.4f}: "
              + ("pinned" if ok else "DRIFT: paste into propagation.py"))  # fmt: skip
        return 0 if ok else 1
    pres = sorted(set(d.pre[d.mapped]))
    pred = predict(c, p, pres, PULSES, list(range(seeds)))
    print_matrix(pred, d)
    real = matrix(pred)
    drugs = {
        drug: matrix(predict(c.blocked(fr), p, pres, (DRUG_PULSES,), list(range(seeds))))
        for drug, fr in DRUGS.items()
    }
    deletion = predict(c.blocked(DELETION), p, pres, (DRUG_PULSES,), list(range(seeds)))
    print_drugs(real, drugs, deletion, d, rec)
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
