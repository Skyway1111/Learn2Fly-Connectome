"""Step 6: the odour bank, the three observation models, and what the KC overlap is made of."""

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the bank, its three observation models and its arms share one home

from __future__ import annotations

import argparse
import contextlib
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from learn2fly.core import connectome, lif, model_identity, parallel
from learn2fly.core.lif import Stimulus
from learn2fly.learning import conditioning, interference, learning
from learn2fly.mushroom_body import kenyon
from learn2fly.validation import reflexes

# Turner 2008's own 25-odorant panel at his 1:1,000, the panel the 6 +- 5% recruitment bar was
# measured on; a name DoOR carries only by CAS resolves through `kenyon.DOOR_CAS`.
TURNER_PANEL = (
    "acetoin", "benzaldehyde", "2-butanone", "2,3-butanedione", "butyl butyrate",
    "ethyl acetate", "ethyl butyrate", "ethyl propionate", "geranyl acetate", "2-heptanone",
    "1-hexanol", "trans-2-hexenal", "isoamyl acetate", "linalool", "4-methylcyclohexanol",
    "methyl salicylate", "3-methylthio-1-propanol", "3-octanol", "1-octen-3-ol",
    "pentyl acetate", "propionic acid", "1-propanol", "gamma-valerolactone",
)  # fmt: skip
# Dropped, never substituted: DoOR indexes neither by name nor by Turner's CAS.
DROPPED = {"pentenal": "1576-87-0", "phenylethanol": "98-85-1"}
# Chen's two blends; his three singles are Turner's already.
BANK = (*TURNER_PANEL, *kenyon.MIXTURES)  # sightline-ok: #26 - TURNER_PANEL then MIXTURES
SEEDS = 6  # Turner's six trials per odour; a seed is a trial of one preparation, not a fly
# Turner 2008's response criterion and sample, quoted in `responded`; his 6 +- 5% is a mean
# and SD across odours over 71 cells (research/mushroom-body/odour-representation.md).
TURNER_SD, TURNER_BIN_MS, TURNER_KCS = 3.5, 200.0, 71
# Chen 2026's calcium axis: one ROI is one KC soma, about 150 to 200 per imaging plane, its
# response a dF/F over 6 s after a 250 ms pulse, every ROI in the correlation vector.
CHEN_ROIS, CHEN_DRAWS = 175, 200
SNRS = (np.inf, 3.0, 2.0, 1.0)  # per-ROI dF/F signal-to-noise; a scan, not a fitted value
APL_MOHM = (120.0, conditioning.APL_LOADED_MOHM)  # the reference cell and the loading control
V_GRADED = (5.0, 20.0)  # the strength arm's effective graded scale beside lif.V_GRADED's 10
KC_ROUTE = (("nt", "gaba"), ("class", "Kenyon_Cell"))  # the KC row of lif.GABA_B_ROUTES
JITTER_MS, LATENCY_GROUPS = 50.0, 10  # the PN timing control's spread and its onset bins
CORRELATED_CV = 0.5  # the shared gain's coefficient of variation, gamma distributed, mean 1
# Each protocol's delivered log10 dilution, liquid dilution times odour-flow fraction: Turner
# 2008's "1:1,000 effective", Chen 2026's 1:50, 1:37.5 and 1:1,000 in a tenth (dose-model.md).
TURNER_DELIVERED = -3.0
CHEN_DELIVERED = {"OCT": -2.699, "MCH": -2.574, "PA": -4.0}
# Hige 2015 STAR Methods: saturated headspace diluted in two air steps "down to 2%", his OCT and MCH.
HIGE_DELIVERED = {"OCT": float(np.log10(0.02)), "MCH": float(np.log10(0.02))}
Dilution = float | dict[str, float] | None


def rates(sub: connectome.Connectome, named: set[str], label: str,
          dilution: Dilution = None) -> np.ndarray:  # fmt: skip
    """Per uniglomerular PN of `sub`, its Olsen rate under `label` at `dilution`."""
    return kenyon.pn_rates(sub, named, label, dilution)


def stimuli(sub: connectome.Connectome, named: set[str], label: str, seed: int,  # noqa: PLR0913 - the graph, its glomeruli, the odour, its trial, the timing arm and the dilution
            timing: str, dilution: Dilution = None) -> list[Stimulus]:  # fmt: skip
    """`label`'s PN drive: independent, a shared gain, or spread onset; marginals matched."""
    idx = np.flatnonzero(kenyon.uniglomerular(sub, named)).astype(np.int32)
    hz, t0, t1 = rates(sub, named, label, dilution), kenyon.T0, kenyon.T0 + kenyon.ODOUR_MS
    if timing == "correlated":
        # One gamma series of mean 1 per ms shared by every PN: the marginal rate does not move.
        rng = np.random.default_rng(seed + 9_000)
        shape = 1 / CORRELATED_CV**2
        return [Stimulus(idx, rng.gamma(shape, 1 / shape, round(t1 - t0)), t0, t1, scale=hz)]
    if timing == "jittered":
        rng = np.random.default_rng(seed + 19_000)
        group = rng.integers(0, LATENCY_GROUPS, idx.size)
        offset = np.linspace(0, JITTER_MS, LATENCY_GROUPS)
        return [
            Stimulus(idx[group == g], 1.0, t0 + offset[g], t1 + offset[g], scale=hz[group == g])
            for g in range(LATENCY_GROUPS)
            if (group == g).any()
        ]
    return [Stimulus(idx, 1.0, t0, t1, scale=hz)]


def run_bank(sub: connectome.Connectome, p: lif.Params, labels: tuple[str, ...], seeds: int,  # noqa: PLR0913 - the graph, the rules, the bank, its trials, the timing and the dilution
             timing: str, dilution: Dilution = None, *, seed_start: int = 0,
             ) -> dict[tuple[str, int], lif.Spikes]:  # fmt: skip
    """One run per (label, seed); the KC raster is the whole observable, so no probe."""
    named = kenyon.glomeruli(sub.reference)
    duration = kenyon.T0 + kenyon.RESPONSE_MS + 200
    plan = [(label, seed) for label in labels for seed in range(seed_start, seed_start + seeds)]
    jobs = [
        lif.Job(sub, p, duration, stimuli(sub, named, label, seed, timing, dilution), seed)
        for label, seed in plan
    ]
    return dict(zip(plan, parallel.run_many(jobs), strict=True))


def protocol(spec: str | None) -> Dilution:
    """A `--dilution`: nothing, a log10 number for the bank, or a recorded protocol's own."""
    # A protocol's model dilution is its delivered one plus `kenyon.HALLEM_FLOW`; the `-declared`
    # names drop that term and read each study's dilution against Hallem's liquid one.
    if spec is None:
        return None
    if spec not in PROTOCOLS:
        return float(spec)
    overrides, flow = PROTOCOLS[spec]
    rest = TURNER_DELIVERED + flow
    out = {label: rest for label in (*BANK, *kenyon.ODOURS)}
    for key, value in overrides.items():
        out[key] = out[kenyon.ODOURS[key]] = value + flow
    return rest if not overrides else out


def shown(spec: str | None, d: Dilution) -> str:
    """One dilution for a heading: the number, or a protocol's default and its own odours."""
    if d is None:
        return "DoOR's own 1:100"
    name = f"{spec}, " if spec else ""
    if not isinstance(d, dict):
        return f"{name}log10 dilution {d:g}"
    over = ", ".join(f"{key} {d[key]:g}" for key in kenyon.ODOURS)
    return f"{name}log10 dilution {d[TURNER_PANEL[0]]:g} with {over}"


PROTOCOLS = {
    "turner": ({}, kenyon.HALLEM_FLOW),
    "turner-declared": ({}, 0.0),
    "chen": (CHEN_DELIVERED, kenyon.HALLEM_FLOW),
    "chen-declared": (CHEN_DELIVERED, 0.0),
    "hige": (HIGE_DELIVERED, kenyon.HALLEM_FLOW),
}


def counts(s: lif.Spikes, kc: np.ndarray) -> np.ndarray:
    """Per KC, its spikes over Turner's 0 to 2 s response window."""
    t0, t1 = kenyon.T0, kenyon.T0 + kenyon.RESPONSE_MS
    window = (s.t_ms >= t0) & (s.t_ms < t1)
    return np.bincount(s.neuron[window], minlength=s.n)[kc].astype(float)


def _bins(s: lif.Spikes, kc: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """Per KC, its spike count in each TURNER_BIN_MS bin of [t0, t1)."""
    n = round((t1 - t0) / TURNER_BIN_MS)
    window = (s.t_ms >= t0) & (s.t_ms < t1)
    at = np.minimum(((s.t_ms[window] - t0) // TURNER_BIN_MS).astype(np.int64), n - 1)
    row = np.full(s.n, -1, np.int64)
    row[kc] = np.arange(kc.size)
    grid = np.zeros((kc.size, n))
    seen = row[s.neuron[window]]
    np.add.at(grid, (seen[seen >= 0], at[seen >= 0]), 1.0)
    return grid


def responded(s: lif.Spikes, kc: np.ndarray, baseline_ms: float) -> np.ndarray:
    """Turner's per-trial criterion: a 0 to 2 s bin above TURNER_SD SDs of the baseline."""
    base = _bins(s, kc, -baseline_ms, 0.0)
    evoked = _bins(s, kc, kenyon.T0, kenyon.T0 + kenyon.RESPONSE_MS)
    return evoked.max(1) > base.mean(1) + TURNER_SD * base.std(1)


def turner_code(got: dict, kc: np.ndarray, labels: tuple[str, ...], seeds: int,
                baseline_ms: float) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Per label, each KC's responding-trial count and Turner's at-least-half-the-trials call."""
    hit = {
        label: np.sum([responded(got[label, s], kc, baseline_ms) for s in range(seeds)], 0)
        for label in labels
    }
    trials = pd.DataFrame(hit, index=pd.Index(kc, name="kc"))
    return trials, trials >= np.ceil(seeds / 2)


def fisher(a: np.ndarray, b: np.ndarray) -> float:
    """The Fisher z of two response vectors' Pearson correlation; nan when either is flat."""
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.arctanh(np.clip(np.corrcoef(a, b)[0, 1], -0.999999, 0.999999)))


def chen_z(a: np.ndarray, b: np.ndarray, snr: float, seed: int) -> tuple[float, float, float]:
    """Chen's axis: CHEN_ROIS somata per fly, per-ROI noise at `snr`; z's mean, SD, valid share."""
    # A draw whose 175 somata are all silent has no correlation. Its share is the report's own
    # warning: a near-silent arm's z rests on the few draws that caught a responder.
    rng = np.random.default_rng(seed + 29_000)
    out = []
    for _ in range(CHEN_DRAWS):
        roi = rng.choice(a.size, min(CHEN_ROIS, a.size), replace=False)
        x, y = a[roi].astype(float), b[roi].astype(float)
        if np.isfinite(snr):
            sd = np.concatenate([x, y]).std() / snr
            x, y = x + rng.normal(0, sd, x.size), y + rng.normal(0, sd, y.size)
        out.append(fisher(x, y))
    ok = np.array(out)[~np.isnan(out)]
    if not ok.size:
        return np.nan, np.nan, 0.0
    return float(ok.mean()), float(ok.std()), ok.size / CHEN_DRAWS


COUNT, BINARY, CHEN = "count", "turner binary", "chen dF/F"  # the axes, named once for the join


def reliability(got: dict, kc: np.ndarray, labels: tuple[str, ...], seeds: int,
                baseline_ms: float) -> pd.DataFrame:  # fmt: skip
    """Repeat reliability per axis: the same odour against itself, the ceiling on every pair z."""
    # The binary code spends every trial, so its repeat is split-half: two disjoint halves of the
    # seeds, each called on its own at-least-half rule, which is the same rule at half the trials.
    pairs = [(i, j) for i in range(seeds) for j in range(i + 1, seeds)]
    halves = (list(range(0, seeds, 2)), list(range(1, seeds, 2)))
    rows = []
    for label in labels:
        c = {s: counts(got[label, s], kc) for s in range(seeds)}
        z = [fisher(c[i], c[j]) for i, j in pairs]
        rows.append((label, COUNT, np.inf, float(np.nanmean(z)), np.nan,
                     float(np.mean(~np.isnan(z)))))  # fmt: skip
        split = [
            np.sum([responded(got[label, s], kc, baseline_ms) for s in half], 0)
            >= np.ceil(len(half) / 2)
            for half in halves
        ]
        rows.append((label, BINARY, np.inf, fisher(*(h.astype(float) for h in split)), np.nan, 1.0))
        for snr in SNRS:
            # reshape, not a bare array: one trial has no pair, and an empty (0,) would index-error
            drawn = np.array([chen_z(c[i], c[j], snr, i * 97 + j) for i, j in pairs]).reshape(-1, 3)
            rows.append((label, CHEN, snr, float(np.nanmean(drawn[:, 0])),
                         float(np.nanmean(drawn[:, 1])), float(drawn[:, 2].mean())))  # fmt: skip
    return pd.DataFrame(rows, columns=["odour", "axis", "snr", "repeat_z", "draw_sd", "valid"])


def reuse(called: pd.DataFrame) -> dict[str, float]:
    """Each KC's share of the bank, and the shared-cell excess over the equal-usage null."""
    # representation.md: for independent odours, expected shared cells are N q^2 + N Var(p_i).
    p = called.to_numpy().mean(1)
    n, q = float(p.size), float(p.mean())
    return {
        "kcs": n, "mean_share": q, "silent_kcs": float((p == 0).mean()),
        "p90_share": float(np.percentile(p, 90)), "max_share": float(p.max()),
        "sum_p2": float((p**2).sum()), "uniform_null": n * q**2,
        "excess_over_null": float((p**2).sum() / max(n * q**2, 1e-12)),
    }  # fmt: skip


def recruitment(got: dict, kc: np.ndarray, code: tuple[pd.DataFrame, pd.DataFrame],
                labels: tuple[str, ...], seeds: int, seed: int = 0) -> pd.DataFrame:  # fmt: skip
    """Per odour, the recruited share on one trial's any-spike rule and on Turner's criterion."""
    trials, called = code
    rng = np.random.default_rng(seed)
    draw = rng.choice(kc.size, min(TURNER_KCS, kc.size), replace=False)
    rows = [
        (label, float((counts(got[label, 0], kc) > 0).mean()), float(called[label].mean()),
         float(called[label].to_numpy()[draw].mean()), float(trials[label].mean() / seeds))
        for label in labels
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=["odour", "any_spike_1_trial", "turner_criterion",
                                       "turner_71_cells", "mean_trials_responding"])  # fmt: skip


def report(sub: connectome.Connectome, p: lif.Params, arm: str, labels: tuple[str, ...],  # noqa: PLR0913 - the graph, the rules, the arm's name, the bank, its trials, the timing arm and the dilution
           seeds: int, timing: str = "independent", dilution: Dilution = None) -> dict:  # fmt: skip
    """One arm: recruitment on both criteria, reliability first, reuse, then the pairs."""
    settings = {"arm": arm, "timing": timing, "dilution": shown(None, dilution)}
    model_identity.print_identity(sub, p, settings=settings)
    kc = np.concatenate(list(kenyon.kcs(sub).values()))
    got = run_bank(sub, p, labels, seeds, timing, dilution)
    censored = [k for k, s in got.items() if s.censored]
    trials, called = turner_code(got, kc, labels, seeds, lif.baseline_ms(sub, p))
    rel = reliability(got, kc, labels, seeds, lif.baseline_ms(sub, p))
    print(f"\n  {arm}: repeat reliability first, the same odour trial against trial, Fisher z; it "
          f"caps every pair z below")  # fmt: skip
    print("  " + rel.groupby(["axis", "snr"])
          .agg(z_mean=("repeat_z", "mean"), z_min=("repeat_z", "min"),
               z_max=("repeat_z", "max"), valid_draws=("valid", "mean")).round(3)
          .to_string().replace("\n", "\n  "))  # fmt: skip
    rec = recruitment(got, kc, (trials, called), labels, seeds)
    print(f"\n  {arm}: recruitment over the {len(labels)}-odour bank, {seeds} trials, {kc.size} "
          f"KCs; Turner's bar {kenyon.TURNER_RECRUITMENT[0]:.0%} +- "
          f"{kenyon.TURNER_RECRUITMENT[1]:.0%} across odours")  # fmt: skip
    print("  " + rec.round(4).to_string(index=False).replace("\n", "\n  "))
    # Per class: the operating points differ by class and a plastic readout is class-specific
    # (research-review-2026-09-16.md "The odour pathway").
    by_class = pd.DataFrame({k: called.loc[idx].sum() for k, idx in kenyon.kcs(sub).items()})
    print(f"  {arm}: recruited per KC class on Turner's criterion, cells\n  "
          + by_class.to_string().replace("\n", "\n  "))  # fmt: skip
    print(f"  across the bank, mean +- SD: any spike on one trial "
          f"{rec.any_spike_1_trial.mean():.4f} +- {rec.any_spike_1_trial.std():.4f}, Turner's "
          f"criterion {rec.turner_criterion.mean():.4f} +- {rec.turner_criterion.std():.4f}, "
          f"on {TURNER_KCS} drawn cells "
          f"{rec.turner_71_cells.mean():.4f} +- {rec.turner_71_cells.std():.4f}; "
          f"{len(censored)} censored runs")  # fmt: skip
    use = reuse(called)
    print(f"\n  {arm}: reuse across the bank, " + ", ".join(f"{k} {v:.4g}" for k, v in use.items()))
    # kenyon.SIMILAR and DISSIMILAR name Chen's blends and his ODOURS keys; the bank's labels
    # are DoOR's names, so a key resolves through ODOURS exactly as `odour_rates` resolves it.
    floor = rel.groupby(["axis", "snr"]).repeat_z.mean()
    rows = []
    for pair in (kenyon.SIMILAR, kenyon.DISSIMILAR):
        at = tuple(kenyon.ODOURS.get(label, label) for label in pair)
        if not set(at) <= set(labels):
            continue
        name = f"{pair[0]} vs {pair[1]}"
        a, b = (counts(got[label, 0], kc) for label in at)
        rows.append((name, COUNT, np.inf, fisher(a, b), np.nan, 1.0))
        ba, bb = (called[label].to_numpy().astype(float) for label in at)
        rows.append((name, BINARY, np.inf, fisher(ba, bb), np.nan, 1.0))
        rows += [(name, CHEN, snr, *chen_z(a, b, snr, 0)) for snr in SNRS]
    pairs = pd.DataFrame(rows, columns=["pair", "axis", "snr", "z", "across_draw_sd", "valid"])
    # A pair z is only ever a share of the repeat z on its own axis: an observation model that
    # lowers the pair lowers the repeat with it, and the ratio is what survives the noise.
    axes = zip(pairs.axis, pairs.snr, strict=True)
    pairs["repeat_z"] = [floor.get((ax, snr), np.nan) for ax, snr in axes]
    pairs["z_over_repeat"] = pairs.z / pairs.repeat_z
    print(
        f"\n  {arm}: pair overlap, Fisher z; Chen's normal sleep reads "
        f"{kenyon.CHEN['similar_z']} similar and {kenyon.CHEN['dissimilar_z']} dissimilar"
    )
    print("  " + pairs.round(3).to_string(index=False).replace("\n", "\n  "))
    return {"recruitment": rec, "reliability": rel, "reuse": use, "pairs": pairs,
            "censored": censored, "called": called.reset_index(), "trials": trials.reset_index(),
            "population": pd.DataFrame({label: np.mean([counts(got[label, seed], kc)
                for seed in range(seeds)], axis=0) for label in labels}, index=pd.Index(kc, name="kc"))
                .reset_index()}  # fmt: skip


def pn_to_kc(sub: connectome.Connectome) -> np.ndarray:
    """Bool per edge: an excitatory edge from a uniglomerular PN onto a KC, one claw each."""
    is_pn, is_kc = np.zeros(sub.n, bool), np.zeros(sub.n, bool)
    is_pn[kenyon.uniglomerular(sub, kenyon.glomeruli(sub.reference))] = True
    is_kc[np.concatenate(list(kenyon.kcs(sub).values()))] = True
    return is_pn[sub.pre] & is_kc[sub.post] & (sub.weight > 0)


def per_claw(sub: connectome.Connectome) -> connectome.Connectome:
    """The PN-to-KC map with one unit of weight per claw: every edge equal, the total preserved."""
    edge = pn_to_kc(sub)
    was = np.abs(sub.weight[edge])
    weight = sub.weight.copy()
    weight[edge] = np.float32(was.mean())
    print(f"\nper-claw drive: {edge.sum():,} PN-to-KC edges at {was.mean():.1f} synapses each, the "
          f"mean of {was.min():.0f} to {was.max():.0f}; claws per KC unchanged")  # fmt: skip
    return replace(sub, weight=weight, in_synapses=None)


def shuffled_pn_to_kc(sub: connectome.Connectome, seed: int) -> connectome.Connectome:
    """The PN-to-KC assignments permuted: every PN's out-degree and every KC's in-degree kept."""
    # Connectome.rewired shuffles the whole graph, which would move the KC-to-MBON edges the
    # learning circuit reads. Permuting `post` inside this edge set alone leaves them untouched.
    edge = np.flatnonzero(pn_to_kc(sub))
    post = sub.post.copy()
    post[edge] = sub.post[np.random.default_rng(seed).permutation(edge)]
    degrees = (np.bincount(a, minlength=sub.n) for a in (post, sub.post))
    kept = np.array_equal(*degrees)
    print(f"\nPN-to-KC shuffle, seed {seed}: {edge.size:,} edges permuted, in-degrees kept {kept}, "
          f"self-pairs unchanged {int((post[edge] == sub.post[edge]).sum())}")  # fmt: skip
    return replace(sub, post=post.astype(np.int32), in_synapses=None)


def odour_cue(circ: conditioning.Circuit, named: set[str], label: str, cells: np.ndarray,
              dilution: Dilution = None) -> interference.Cue:  # fmt: skip
    """`label` as step 5's Cue: the odour on the boundary PNs, read on its recruited KCs."""
    return interference.Cue(
        label,
        cells,
        lambda t0, _p, _ms: [kenyon.odour_stimulus(circ.sub, named, label, t0, dilution)],
    )


def trained(c: connectome.Connectome, sub: connectome.Connectome, p: lif.Params, seeds: int,  # noqa: PLR0913 - the graph, the circuit, the rules, the trials, the APL, the null and the dilution
            mohm: float, *, shuffle: bool = False, dilution: Dilution = None) -> None:  # fmt: skip
    """Step 5's train on odour-driven cues: B's change against the share this step measured."""
    circ = conditioning.circuit(c, sub=shuffled_pn_to_kc(sub, 0) if shuffle else sub)
    named = kenyon.glomeruli(c)
    labels = (*kenyon.SIMILAR, kenyon.DISSIMILAR[1])
    with conditioning.apl_resistance(mohm):
        got = run_bank(circ.sub, p, labels, seeds, "independent", dilution)
        kc = np.concatenate(list(kenyon.kcs(circ.sub).values()))
        _, called = turner_code(got, kc, labels, seeds, lif.baseline_ms(circ.sub, p))
        cells = {label: kc[called[label].to_numpy()] for label in labels}
        for label in labels:
            onto = np.isin(circ.plastic.pre.to_numpy(), cells[label])
            print(f"  {label}: {cells[label].size} KCs on Turner's criterion, "
                  f"{int(onto.sum())} plastic edges onto {conditioning.PRIMARY}")  # fmt: skip
        geometry = learning.Geometry(kenyon.ODOUR_MS, 20.0, learning.RECORD.pulses)
        for name, pair in (("similar", kenyon.SIMILAR), ("dissimilar", kenyon.DISSIMILAR)):
            if min(cells[label].size for label in pair) == 0:
                print(f"\n  {name} {pair}: a cue recruits no KC, no training run")
                continue
            cues = [odour_cue(circ, named, label, cells[label], dilution) for label in pair]
            share = interference.shared_share(circ, cues[0].cells, cues[1].cells)
            runner, changes = interference.train(c, circ, p, seeds, cues, geometry=geometry)
            print(f"\n  {name} {pair}, {'shuffled' if shuffle else 'real'} PN-to-KC, APL "
                  f"{mohm:g} MOhm: measured shared share {share:.4f}")  # fmt: skip
            g4 = changes[changes.compartment == interference.GAMMA4]
            print("  " + g4.round(5).to_string(index=False).replace("\n", "\n  "))
            w = interference.weights(circ, cues[0].cells, cues[1].cells)
            at = g4[g4.stage == "reverse_a"]
            a_change = interference.group_mean(at, w, ["a_only", "shared"])
            b_change = interference.group_mean(at, w, ["shared", "b_only"])
            ratio = b_change / a_change if a_change else np.nan
            print(f"  under A's reversal: A's gamma-4 change {a_change:.5f}, B's {b_change:.5f}, "
                  f"B over A {ratio:.4f} against the measured share {share:.4f}")  # fmt: skip
            untouched = changes[changes.group == "untouched"]
            print(f"  untouched strengths: max |change| {untouched.change.abs().max():.3g}, "
                  f"{int(untouched.moved.sum())} moved")  # fmt: skip
            print("  " + runner.frame().round(4).to_string(index=False).replace("\n", "\n  "))


@contextlib.contextmanager
def routes(extra: dict):
    """`lif.ROUTES` with `extra` merged for the block: a mechanism in force, then out again."""
    kept = lif.ROUTES
    lif.ROUTES = kept | extra
    try:
        yield
    finally:
        lif.ROUTES = kept


@contextlib.contextmanager
def graded(mv: float):
    """`lif.V_GRADED` at `mv` for the block, the strength arm's effective scale."""
    kept = lif.V_GRADED
    lif.V_GRADED = mv
    try:
        yield
    finally:
        lif.V_GRADED = kept


def apl_arms(c: connectome.Connectome, sub: connectome.Connectome, p: lif.Params,  # noqa: PLR0913 - the graph, the circuit, the rules, the bank, its trials and the dilution
             labels: tuple[str, ...], seeds: int, dilution: Dilution = None) -> None:  # fmt: skip
    """Strength, locality at matched loading, and slow persistence, each on the same bank."""
    reference, loaded = APL_MOHM
    nodes = kenyon.apl_compartments(sub, c)
    for mohm in APL_MOHM:  # strength, and the loading control the locality arm is matched to
        with conditioning.apl_resistance(mohm):
            report(sub, p, f"whole APL, {mohm:g} MOhm", labels, seeds, dilution=dilution)
    with conditioning.apl_resistance(reference):  # locality at the matched aggregate load
        name = f"{nodes.select(['APL']).size} APL nodes, {reference:g} MOhm"
        report(nodes, p, name, labels, seeds, dilution=dilution)
    report(sub.silenced(sub.select(["APL"])), p, "APL silenced", labels, seeds, dilution=dilution)
    for mv in V_GRADED:  # strength again, on the graded cell's output scale
        with conditioning.apl_resistance(loaded), graded(mv):
            report(sub, p, f"whole APL, {loaded:g} MOhm, V_GRADED {mv:g}", labels, seeds,
                   dilution=dilution)  # fmt: skip
    with routes({KC_ROUTE: lif.GABA_B_ROUTES[KC_ROUTE]}):
        with conditioning.apl_resistance(loaded):
            report(sub, p, f"whole APL, {loaded:g} MOhm, KC GABA-B in force", labels, seeds,
                   dilution=dilution)  # fmt: skip
        # Inada's offsets are read on his own reference cell, not on the odour arm's loading
        # control, so this call re-enters at 120 MOhm with the slow route still in force.
        with conditioning.apl_resistance(reference):
            print(f"\n  the Inada figures at the hold, KC GABA-B in force, APL {reference:g} MOhm")
            kenyon.main(0, circuit=True, held=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank", action="store_true", help="the reference arm over the odour bank")
    ap.add_argument("--apl", action="store_true", help="strength, locality and persistence arms")
    ap.add_argument("--claws", action="store_true", help="the equal-weight-per-claw drive map")
    ap.add_argument("--pn", action="store_true", help="correlated and jittered PN trains")
    ap.add_argument("--trained", action="store_true", help="step 5's train on odour-driven cues")
    ap.add_argument("--shuffle", action="store_true", help="--trained on shuffled PN-to-KC edges")
    ap.add_argument("--dry", action="store_true", help="the bank's rates and job count, no launch")
    ap.add_argument("--held", action="store_true", help="Inada's holding current")
    ap.add_argument(
        "--frame",
        choices=list(kenyon.FRAMES),
        default=kenyon.FRAME,
        help="the KC frame under --held: the candidate or the reference arm",
    )
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--odours", type=int, default=len(BANK), help="the first N of the bank")
    # The reference 120 MOhm whole cell leaves under 0.03% of KCs recruited on every arm
    # (apl-controls.md), so the bank, claw and PN arms run at the loading control by default.
    ap.add_argument("--apl-mohm", type=float, default=APL_MOHM[1], help="these arms' APL cell")
    ap.add_argument("--dilution", action="append", help="repeatable: a log10 dilution through "
                    "the dose model, or one of " + ", ".join(PROTOCOLS))  # fmt: skip
    ap.add_argument("--graded", type=float, help="these arms' `lif.V_GRADED`, the graded APL's "
                    "output scale; the default is lif.V_GRADED itself")  # fmt: skip
    a = ap.parse_args(argv)
    held = kenyon.preparation(frame=a.frame) if a.held else contextlib.nullcontext()
    scale = graded(a.graded) if a.graded else contextlib.nullcontext()
    with held, scale:
        return _run(a, BANK[: a.odours])


def _run(a: argparse.Namespace, labels: tuple[str, ...]) -> int:
    c = connectome.load()
    p = reflexes.PARAMS
    sub, rows, share = kenyon.mushroom_body(c)
    named = kenyon.glomeruli(c)
    print(f"PARAMS: {p}")
    print(f"bank: {len(labels)} stimuli, {len(TURNER_PANEL)} of Turner 2008's 25 odorants in DoOR "
          f"plus {len(kenyon.MIXTURES)} Chen blends; dropped "
          + ", ".join(f"{k} (CAS {v})" for k, v in DROPPED.items()))  # fmt: skip
    print(f"the mushroom body alone: {sub.n - rows.size:,} cells, {rows.size:,} boundary cells at "
          f"{share:.1%} of their input synapses, {a.seeds} trials per odour")  # fmt: skip
    for spec in a.dilution or [None]:
        d = protocol(spec)
        hz = pd.DataFrame(
            [(label, *np.percentile(rates(sub, named, label, d), [50, 90, 100])) for label in labels],
            columns=["odour", "pn_hz_p50", "pn_hz_p90", "pn_hz_max"],
        )  # fmt: skip
        print("\n  the bank's prescribed PN rates over the circuit's uniglomerular PNs, at "
              + shown(spec, d))  # fmt: skip
        print("  " + hz.round(1).to_string(index=False).replace("\n", "\n  "))
        if a.dry:
            print(f"\n  {len(labels) * a.seeds} runs per arm")
            continue
        at = f"APL {a.apl_mohm:g} MOhm, V_GRADED {lif.V_GRADED:g}"
        at += "" if d is None else f", dilution {spec}"
        with conditioning.apl_resistance(a.apl_mohm):
            if a.bank:
                report(sub, p, f"reference, {at}", labels, a.seeds, dilution=d)
            if a.claws:
                report(per_claw(sub), p, f"per-claw drive, {at}", labels, a.seeds, dilution=d)
            if a.pn:
                for timing in ("correlated", "jittered"):
                    report(sub, p, f"PN control, {timing}, {at}", labels, a.seeds, timing, d)
        # `trained` opens the APL resistance itself, so it stays outside that block
        if a.trained:
            trained(c, sub, p, a.seeds, a.apl_mohm, shuffle=a.shuffle, dilution=d)
    if a.dry:
        return 0
    if a.apl:  # at the last --dilution given, DoOR's own scale without one
        apl_arms(c, sub, p, labels, a.seeds, protocol(a.dilution[-1]) if a.dilution else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
