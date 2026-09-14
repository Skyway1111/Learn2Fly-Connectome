"""The operating point as an output: the antennal lobe alone under three inhibition mechanisms
(9b), then the full graph's static read and the controller (9c)."""

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the local experiment, the static read and the controller share the operating point's home

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

import connectome
import lif
import parallel
from lif import Stimulus

if TYPE_CHECKING:
    from collections.abc import Iterator

AL_CLASSES = ["ALPN", "ALLN", "ALIN", "ALON"]
ORN = ("class", "olfactory")
# The three settings of ROUTES compared one at a time (docs/plans/2026-09-13-self-regulation.md
# 9b): the fast conductance alone, fast plus the postsynaptic GABA-B rows, fast plus the
# presynaptic row on the ORN terminals.
MECHANISMS = {
    "fast": {},
    "postsynaptic": {k: v for k, v in lif.GABA_B_ROUTES.items() if k[1] != ORN},
    "presynaptic": {k: v for k, v in lif.GABA_B_ROUTES.items() if k[1] == ORN},
}
# Kazama and Wilson 2008: the unitary ORN-to-PN EPSP, 6.19 +- 0.45 mV, flat across glomeruli;
# the physiological gain is the one at which a DM6 PN reads it (`physiological_gain`).
EPSP_MV = 6.19
EPSP_SEM = 0.45
GLOMERULUS = "DM6"
GRID = (1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)  # fractions of the physiological gain, fixed
# The recorded rest rates the local score reads (research/physiology-by-family.md "Baseline"):
# PN 1 to 5 Hz (Kazama and Wilson 2009), LN 2.3 +- 0.2 (Wilson and Laurent 2005) to 4.6 +- 2.8
# (Nagel and Wilson 2016).
REST_HZ = {"ALPN": (1.0, 5.0), "ALLN": (2.3, 4.6)}
LN_REST_HZ = (2.3 + 4.6) / 2  # the mean of the two LN recordings, PRE_HALF's rate
# Nagel 2015 Fig 1c under a 10 Hz train: the EPSC keeps 0.78 per spike and recovers over 893 ms
# (lif.DEPRESSION), so the tenth EPSP is this fraction of the first; a calibration row.
TRAIN_HZ, TRAIN_N = 10.0, 10
TRAIN_TENTH = 0.34
REST_MS, T0_MS = 500.0, 100.0
SEEDS = 3
# Bhandawat 2007 Fig 6a: the PN's peak 100 ms rate against its ORNs' for seven glomeruli, the
# withheld local target; the model is driven at these ORN rates for 500 ms.
TRANSFORM_GLOMERULI = ["DL1", "DM1", "DM2", "DM3", "DM4", "VA2", "VM2"]
TRANSFORM_HZ = (0.0, 25.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0)
TRANSFORM_MS = 500.0
PEAK_MS = 100.0
# Hallem and Carlson 2006's rates for the mixture's odour per MaleCNS ORN type (build_odour.py)
ODOUR_TARGETS = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/hallem-2006/odour.parquet"
# The withheld transform, digitized by build_bhandawat.py after the prediction was committed;
# the score fixed with the prediction (research/inhibition-by-receptor.md): over the curve rows
# inside the axes, the correlation above TRANSFORM_R and the RMS error under TRANSFORM_RMS of
# the digitized range.
TRANSFORM_TARGETS = "C:/Users/skywa/Desktop/claude-code/Learn2Fly/data/bhandawat-2007/transform.parquet"
TRANSFORM_R = 0.8
TRANSFORM_RMS = 1 / 3


@contextlib.contextmanager
def routes(table: dict) -> Iterator[None]:
    """`lif.ROUTES` set to `table` for the block; `lif.routed` follows it."""
    kept = lif.ROUTES
    lif.ROUTES = table
    try:
        yield
    finally:
        lif.ROUTES = kept


def antennal_lobe(c: connectome.Connectome) -> tuple[connectome.Connectome, np.ndarray, float]:
    """The lobe's four classes and the ORNs, plus every neuron presynaptic to them as a forced
    boundary cell (its own inputs zeroed): the subgraph with the full graph's anatomy, the
    boundary's rows, and the boundary's share of the lobe's input synapses."""
    lobe = c.neurons["class"].isin([*AL_CLASSES, ORN[1]]).to_numpy()
    pre = c.pre
    onto = lobe[c.post]
    outside = onto & ~lobe[pre]
    boundary = np.unique(pre[outside])
    idx = np.union1d(np.flatnonzero(lobe), boundary)
    sub = c.subgraph(idx)
    rows = np.searchsorted(idx, boundary)
    quiet = np.zeros(sub.n, bool)
    quiet[rows] = True
    weight = np.where(quiet[sub.post], np.float32(0), sub.weight)
    share = float(np.abs(c.weight[outside]).sum() / np.abs(c.weight[onto]).sum())
    return replace(sub, weight=weight), rows, share


def synapses_per_orn(c: connectome.Connectome, glomerulus: str = GLOMERULUS) -> float:
    """The median synapses one of the glomerulus's ORNs puts on one of its uniglomerular PNs."""
    pn, orn = c.select([f"{glomerulus}_adPN"]), c.select([f"ORN_{glomerulus}"])
    on = np.zeros(c.n, bool)
    on[pn] = True
    counts = []
    for i in orn:
        e = slice(c.ptr[i], c.ptr[i + 1])
        counts.extend(np.abs(c.weight[e][on[c.post[e]]]).tolist())
    return float(np.median(counts))


def unitary_epsp(c: connectome.Connectome, p: lif.Params, glomerulus: str = GLOMERULUS) -> float:
    """The peak mV one ORN spike makes in a resting PN of the glomerulus, no network: its
    synapses per ORN, the rule's resistance and the PN's membrane through the kernel's step."""
    pn = c.select([f"{glomerulus}_adPN"])[0]
    r = lif.resistance(c)[pn]
    rest, _, _, tau_m = (column[pn] for column in lif.operating_point(c, p))
    ge, ag, am = synapses_per_orn(c, glomerulus) * p.gain * lif.G_SYN, np.exp(-p.dt / p.tau_s), np.exp(-p.dt / tau_m)
    v = peak = rest
    for _ in range(p.steps(10 * max(tau_m, p.tau_s))):
        total = r * ge
        v_inf = (rest + r * ge * lif.E_E) / (1 + total)
        v = v_inf + (v - v_inf) * am * np.exp(-p.dt / tau_m * total)
        ge *= ag
        peak = max(peak, v)
    return peak - rest


def physiological_gain(c: connectome.Connectome, p: lif.Params | None = None) -> float:
    """The gain at which `unitary_epsp` reads EPSP_MV, by bisection."""
    p = p or lif.Params(gain=1.0)
    lo, hi = 1e-4, 10.0
    for _ in range(50):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if unitary_epsp(c, replace(p, gain=mid)) < EPSP_MV else (lo, mid)
    return float(np.sqrt(lo * hi))


def pre_half(c: connectome.Connectome) -> float:
    """nS per unit gain of slow-route conductance on the median ORN terminal under the recorded LN
    rest rate: its GABAergic LN synapses x G_SYN x the row's share x tau_gb x LN_REST_HZ."""
    orn = lif.by_family(c, {ORN: 1.0}, 0.0) > 0
    gaba = (c.neurons.nt == "gaba").to_numpy()
    with routes(lif.ROUTES | MECHANISMS["presynaptic"]):
        slow = np.abs(lif.routed(c)[1])
    onto = np.bincount(c.post, slow * gaba[c.pre], c.n)[orn]
    tau = lif.by_family(c, lif.GABA_B, lif.TAU_GB)[orn]
    return float(np.median(onto * lif.G_SYN * tau / 1000 * LN_REST_HZ))


def epsp_jobs(c: connectome.Connectome, p: lif.Params, seed: int) -> list[lif.Job]:
    """Two paired runs, with and without one extra spike of one ORN of the glomerulus at T0_MS,
    the PN probed: their voltage difference is the unitary EPSP under the network's own
    background, and a train of TRAIN_N spikes at TRAIN_HZ the same way for the depression."""
    pn, orn = c.select([f"{GLOMERULUS}_adPN"])[:1], c.select([f"ORN_{GLOMERULUS}"])[:1]
    one = Stimulus(orn, 1000 / p.dt, T0_MS, T0_MS + p.dt)
    train = [Stimulus(orn, 1000 / p.dt, t, t + p.dt) for t in T0_MS + np.arange(TRAIN_N) * 1000 / TRAIN_HZ]
    ms = T0_MS + TRAIN_N * 1000 / TRAIN_HZ + 200
    return [
        lif.Job(c, p, ms, [], seed, pn),
        lif.Job(c, p, ms, [one], seed, pn),
        lif.Job(c, p, ms, train, seed, pn),
    ]


def read_epsps(spikes: list[lif.Spikes], p: lif.Params) -> tuple[float, float]:
    """The unitary EPSP's peak mV and the tenth train EPSP over the first, from the paired runs."""
    base, one, train = (s.v[0] for s in spikes)
    at = p.steps(T0_MS)
    window = p.steps(60.0)  # the peak within this of the spike
    unitary = float((one - base)[at : at + window].max())
    step = p.steps(1000 / TRAIN_HZ)
    diff = train - base
    peaks = [diff[at + k * step : at + k * step + window].max() for k in range(TRAIN_N)]
    return unitary, float(peaks[-1] / peaks[0]) if peaks[0] > 0 else np.nan


def rest_job(c: connectome.Connectome, p: lif.Params, seed: int) -> lif.Job:
    return lif.Job(c, p, REST_MS, [], seed)


def local(c: connectome.Connectome, gains: dict[str, float], seeds: int = SEEDS) -> pd.DataFrame:
    """Per mechanism, gain and seed on the lobe: PN and LN rest Hz, the unitary EPSP, the
    train's tenth over first, and whether any run was censored."""
    sub, _, _ = antennal_lobe(c)
    fam = {name: np.flatnonzero((sub.neurons["class"] == name).to_numpy()) for name in REST_HZ}
    rows = []
    for mechanism, table in MECHANISMS.items():
        with routes(lif.ROUTES | table):
            plan, jobs = [], []
            for label, gain in gains.items():
                p = lif.Params(gain=gain)
                for seed in range(seeds):
                    plan.append((label, gain, seed))
                    jobs += [rest_job(sub, p, seed), *epsp_jobs(sub, p, seed)]
            got = parallel.run_many(jobs)
        for k, (label, gain, seed) in enumerate(plan):
            rest, *paired = got[4 * k : 4 * k + 4]
            unitary, tenth = read_epsps(paired, lif.Params(gain=gain))
            rows.append((
                mechanism, label, gain, seed, rest.rate(fam["ALPN"], 0, REST_MS),
                rest.rate(fam["ALLN"], 0, REST_MS), unitary, tenth,
                any(s.censored for s in (rest, *paired)),
            ))  # fmt: skip
    return pd.DataFrame(rows, columns=[
        "mechanism", "grid", "gain", "seed", "pn_hz", "ln_hz", "epsp_mv", "tenth", "censored",
    ])  # fmt: skip


def passes(row: pd.Series) -> bool:
    """PN and LN rest inside the recorded spread and no run past a cap."""
    return bool(
        not row.censored
        and REST_HZ["ALPN"][0] <= row.pn_hz <= REST_HZ["ALPN"][1]
        and REST_HZ["ALLN"][0] <= row.ln_hz <= REST_HZ["ALLN"][1]
    )


def print_local(c: connectome.Connectome, seeds: int = SEEDS) -> pd.DataFrame:
    sub, rows, share = antennal_lobe(c)
    print(f"antennal lobe: {sub.n - rows.size:,} cells of {AL_CLASSES} and ORNs, {rows.size:,} "
          f"boundary cells forced at 0 Hz supplying {share:.1%} of the lobe's input synapses; "
          f"{sub.post.size:,} edges")  # fmt: skip
    phys = physiological_gain(c)
    print(f"unitary ORN-to-PN EPSP in a {GLOMERULUS} PN, {synapses_per_orn(c):.0f} synapses per ORN "
          f"onto {lif.resistance(c)[c.select([f'{GLOMERULUS}_adPN'])[0]] * 1000:.0f} MOhm: reads "
          f"{EPSP_MV} mV at gain {phys:.4f}, the physiological gain; PRE_HALF {lif.PRE_HALF} "
          f"nS per unit gain ({pre_half(c):.3f} from the median terminal)")  # fmt: skip
    gains = {f"{f:g}": f * phys for f in GRID}
    table = local(c, gains, seeds)
    print(f"\n  {'mechanism':13s}{'gain':>8s}{'PN Hz':>8s}{'LN Hz':>8s}{'EPSP mV':>9s}{'10th/1st':>9s}"
          f"{'censored':>9s}  rest inside the recorded spread (PN {REST_HZ['ALPN']}, LN "
          f"{REST_HZ['ALLN']}), EPSP {EPSP_MV} +- {EPSP_SEM}, tenth {TRAIN_TENTH}")  # fmt: skip
    mean = table.groupby(["mechanism", "grid"], sort=False).mean(numeric_only=True)
    for (mechanism, label), r in mean.iterrows():
        ok = passes(r)
        print(f"  {mechanism:13s}{r.gain:8.4f}{r.pn_hz:8.2f}{r.ln_hz:8.2f}{r.epsp_mv:9.2f}"
              f"{r.tenth:9.2f}{r.censored:9.0%}  {'pass' if ok else ''}{'' if label != '1' else '  <- physiological'}")  # fmt: skip
    verdict = {m: passes(mean.loc[(m, "1")]) for m in MECHANISMS}
    print("\n  at the physiological gain: " + ", ".join(f"{m} {'passes' if ok else 'fails'}"
                                                       for m, ok in verdict.items()))  # fmt: skip
    return table


def transform(c: connectome.Connectome, p: lif.Params, seeds: int = SEEDS) -> pd.DataFrame:
    """Bhandawat's transform: each glomerulus's ORNs at TRANSFORM_HZ for TRANSFORM_MS, the PNs'
    peak PEAK_MS rate over the stimulus minus their rate before it, seed mean."""
    sub, _, _ = antennal_lobe(c)
    plan, jobs = [], []
    for g in TRANSFORM_GLOMERULI:
        orn, pn = sub.select([f"ORN_{g}"]), sub.select([f"{g}_adPN", f"{g}_lPN", f"{g}_vPN"])
        for hz in TRANSFORM_HZ:
            for seed in range(seeds):
                plan.append((g, hz, seed, pn))
                stim = [Stimulus(orn, hz, T0_MS, T0_MS + TRANSFORM_MS)] if hz else []
                jobs.append(lif.Job(sub, p, T0_MS + TRANSFORM_MS + 100, stim, seed))
    # One glomerulus per launch: an ignited lobe fires a million spikes in a run, so each run
    # needs the full record cap, which a launch of 168 would divide eightfold.
    got = parallel.run_many(jobs, batch=len(TRANSFORM_HZ) * seeds)
    rows = []
    for (g, hz, seed, pn), s in zip(plan, got, strict=True):
        before = s.rate(pn, 0, T0_MS)
        peaks = [s.rate(pn, t, t + PEAK_MS) for t in np.arange(T0_MS, T0_MS + TRANSFORM_MS - PEAK_MS + 1, 10)]
        rows.append((g, hz, seed, max(peaks) - before, s.censored))
    df = pd.DataFrame(rows, columns=["glomerulus", "orn_hz", "seed", "pn_hz", "censored"])
    return df.groupby(["glomerulus", "orn_hz"], as_index=False).agg(pn_hz=("pn_hz", "mean"), censored=("censored", "any"))


def score_transform(pred: pd.DataFrame) -> tuple[float, float, float, bool]:
    """The prediction against the digitized curves: correlation, RMS error in Hz, the digitized
    range, and whether both bars are met."""
    obs = pd.read_parquet(TRANSFORM_TARGETS).query("kind == 'curve'")
    both = obs.merge(pred, on=["glomerulus", "orn_hz"], suffixes=("_obs", "_pred"))
    varies = both.pn_hz_pred.std() > 0  # a constant prediction has no correlation
    r = float(np.corrcoef(both.pn_hz_obs, both.pn_hz_pred)[0, 1]) if varies else 0.0
    rms = float(np.sqrt(((both.pn_hz_obs - both.pn_hz_pred) ** 2).mean()))
    span = float(both.pn_hz_obs.max() - both.pn_hz_obs.min())
    return r, rms, span, r > TRANSFORM_R and rms < TRANSFORM_RMS * span


def print_transform(pred: pd.DataFrame) -> None:
    wide = pred.pivot_table(index="glomerulus", columns="orn_hz", values="pn_hz")
    print(f"\n  PN peak {PEAK_MS:.0f} ms rate above rest, Hz, against the ORN rate (Bhandawat 2007 "
          f"Fig 6a's axes), seed mean:")  # fmt: skip
    print("  " + wide.round(1).to_string().replace("\n", "\n  "))
    if pred.censored.any():
        print("  censored: " + ", ".join(f"{r.glomerulus} at {r.orn_hz:.0f} Hz" for r in pred[pred.censored].itertuples()))
    if Path(TRANSFORM_TARGETS).exists():
        r, rms, span, ok = score_transform(pred)
        print(f"  against Bhandawat 2007 Fig 6a over the {len(TRANSFORM_GLOMERULI) * 7} points inside"
              f" the axes: r {r:.2f} (bar {TRANSFORM_R}), RMS {rms:.1f} Hz (bar {TRANSFORM_RMS:.2f} x"
              f" the digitized range {span:.0f}), {'passes' if ok else 'fails'}")  # fmt: skip


# 9c. The full graph: the static read over the gain grid, then one controller at a time, the
# per-neuron threshold distance d_i moved one multiplicative step toward its family's target
# rate over the mixture's unstimulated windows, run to its fixed point and frozen.
TAG = "9c"  # the tag `Params.operating` names; the cache is per tag, wiring key and gain
# Recorded rest rates in Hz per family, the controller's targets: PN 4.6 +- 4.2 (Turner 2008),
# LN the mean of 2.3 (Wilson and Laurent 2005) and 4.6 (Nagel and Wilson 2016), KC 0.1 +- 0.4
# (Turner 2008), ring neurons R1 4.5 and R3a 5.2 (Okubo 2020), DNp07 and DNp10 silent (Ache
# 2019 Nat Neurosci), and the motor neurons with them, OUTPUT: their muscles are still at rest
# (Gordon and Scott 2009's MN9 fires with the extension, and the proboscis is retracted).
# Every other family takes the median of these; MBON-a3's 12 Hz and WL-L's 31 Hz are withheld
# and never enter. Forced terminals and graded cells keep their static distance: the
# controller regulates spiking cells the kernel fires.
TARGET_HZ = {"ALPN": 4.6, "ALLN": LN_REST_HZ, "KC": 0.1, "ring": 5.0, "DN": 0.0}
OUTPUT = ["descending_neuron", "cb_motor", "vnc_motor"]  # superclasses at TARGET_HZ["DN"]
ETA = 0.5  # the step: d_i <- d_i ((r_i + FLOOR_HZ) / (target_i + FLOOR_HZ)) ** ETA
FLOOR_HZ = 0.2  # the rate a silent cell and a silent target are read at, so a step is finite
BOUNDS_MV = (2.0, 80.0)  # d_i's range
TOLERANCE = 0.03  # the largest |log step| under which the iteration has converged
MAX_ITER = 25
CYCLE = 4  # iterations alternating between every trial censored and none: no fixed point
CAP_HZ = 100.0  # a censored trial counts every unforced neuron at this rate
SUGAR_HZ = (100.0, 20.0)
ODOUR_MS = (200.0, 700.0)
APL_HZ = 100.0  # the perturbation: APL over-activated at this rate
PERTURB_ITER = 6  # iterations under the perturbation, then as many released


def targets(c: connectome.Connectome) -> np.ndarray:
    """Per neuron, the target rest rate in Hz."""
    n = c.neurons
    out = np.full(c.n, float(np.median(list(TARGET_HZ.values()))))
    out[(n["class"] == "ALPN").to_numpy()] = TARGET_HZ["ALPN"]
    out[(n["class"] == "ALLN").to_numpy()] = TARGET_HZ["ALLN"]
    out[(n["class"] == "Kenyon_Cell").to_numpy()] = TARGET_HZ["KC"]
    out[n.type.fillna("").str.match(r"^ER\d").to_numpy()] = TARGET_HZ["ring"]
    out[n.superclass.isin(OUTPUT).to_numpy()] = TARGET_HZ["DN"]
    return out


def odour(c: connectome.Connectome) -> Stimulus:
    """Ethyl butyrate: each mapped ORN type at Hallem and Carlson 2006's response above its
    spontaneous rate for ODOUR_MS, the larger response where two receptors share a type."""
    table = pd.read_parquet(ODOUR_TARGETS).groupby("type").response_hz.max().clip(lower=0)
    idx, scale = [], []
    for name, hz in table.items():
        cells = c.select([name])
        idx.append(cells)
        scale.append(np.full(cells.size, hz))
    return Stimulus(np.concatenate(idx), 1.0, ODOUR_MS[0], ODOUR_MS[1], np.concatenate(scale))


def mixture(c: connectome.Connectome, p: lif.Params, seed: int) -> list[tuple[lif.Job, list]]:
    """The controller's four trials with their unstimulated windows: rest, sugar at SUGAR_HZ,
    the odour. No loom, no bitter (CLAUDE.md "Model welfare")."""
    import reflexes  # noqa: PLC0415 - the gate owns the sugar cells

    sugar = c.select(reflexes.SUGAR)
    trials = [(lif.Job(c, p, REST_MS, [], seed), [(0.0, REST_MS)])]
    for hz in SUGAR_HZ:
        job = lif.Job(c, p, 1000.0, [Stimulus(sugar, hz, 200.0, 800.0)], seed)
        trials.append((job, [(0.0, 200.0), (800.0, 1000.0)]))
    job = lif.Job(c, p, 1000.0, [odour(c)], seed)
    trials.append((job, [(0.0, ODOUR_MS[0]), (ODOUR_MS[1], 1000.0)]))
    return trials


def rates(c: connectome.Connectome, p: lif.Params, seeds: int) -> tuple[np.ndarray, int]:
    """Per neuron, the Hz over the mixture's unstimulated windows, seed mean; censored count."""
    trials = [t for seed in range(seeds) for t in mixture(c, p, seed)]
    got = parallel.run_many([job for job, _ in trials])
    total = np.zeros(c.n)
    seconds = 0.0
    censored = 0
    for (_, windows), s in zip(trials, got, strict=True):
        span = sum(t1 - t0 for t0, t1 in windows) / 1000
        seconds += span
        if s.censored:
            censored += 1
            total += CAP_HZ * span
            continue
        for t0, t1 in windows:
            total += np.bincount(s.neuron[(s.t_ms >= t0) & (s.t_ms < t1)], minlength=c.n)
    return total / seconds, censored


def distances(c: connectome.Connectome, p: lif.Params) -> np.ndarray:
    """The threshold distance the static read gives every neuron, the controller's start."""
    rest, v_th, _, _ = lif.operating_point(c, replace(p, operating=None))
    return v_th - rest


def step(d: np.ndarray, r: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.clip(d * ((r + FLOOR_HZ) / (target + FLOOR_HZ)) ** ETA, *BOUNDS_MV)


def iterate(
    c: connectome.Connectome, p: lif.Params, seeds: int, d: np.ndarray | None = None,
    iterations: int = MAX_ITER, tag: str = "iterating",
) -> tuple[np.ndarray, pd.DataFrame, bool]:  # fmt: skip
    """The controller from `d` (the static distances when None): the landed d_i, a row per
    iteration with the largest step, the censored count and the family rates, and whether the
    largest step fell under TOLERANCE; a CYCLE-long alternation ends the run without."""
    d = distances(c, p) if d is None else d.copy()
    goal = targets(c)
    fam = families(c)
    held = (lif.spontaneous(c) > 0) | (lif.by_family(c, lif.GRADED, 0.0) > 0)
    p = replace(p, operating=tag)
    rows, converged = [], False
    for k in range(iterations):
        lif.OPERATING[lif.operating_name(c, p)] = d
        r, censored = rates(c, p, seeds)
        new = step(d, r, goal)
        new[held] = d[held]
        largest = float(np.abs(np.log(new / d)).max())
        rows.append({"iteration": k, "largest_step": largest, "censored": censored,
                     **{name: float(r[idx].mean()) for name, idx in fam.items()}})  # fmt: skip
        print(f"  iteration {k:2d}: largest step {largest:.3f}, censored {censored}, "
              + ", ".join(f"{name} {r[idx].mean():.2f}" for name, idx in fam.items()), flush=True)
        d = new
        if largest < TOLERANCE:
            converged = True
            break
        last = [row["censored"] for row in rows[-CYCLE:]]
        evens, odds = set(last[::2]), set(last[1::2])
        if len(last) == CYCLE and len(evens) == len(odds) == 1 and evens != odds and {0} in (evens, odds):
            print("  a cycle between the ignited and the silent brain: no fixed point", flush=True)
            break
    lif.OPERATING[lif.operating_name(c, p)] = d
    return d, pd.DataFrame(rows), converged


def families(c: connectome.Connectome) -> dict[str, np.ndarray]:
    """The families the controller reports: the targets' and the two withheld ones."""
    n = c.neurons
    return {
        "PN": np.flatnonzero((n["class"] == "ALPN").to_numpy()),
        "LN": np.flatnonzero((n["class"] == "ALLN").to_numpy()),
        "KC": np.flatnonzero((n["class"] == "Kenyon_Cell").to_numpy()),
        "ring": np.flatnonzero(n.type.fillna("").str.match(r"^ER\d").to_numpy()),
        "DN": np.flatnonzero(n.superclass.isin(OUTPUT).to_numpy()),
        "MBON-a3": c.select(["MBON14"]),
        "WL-L": c.select(["LAL138"]),
    }


def cache_path(c: connectome.Connectome, p: lif.Params) -> Path:
    return Path(lif.OPERATING_DIR) / f"{lif.operating_name(c, replace(p, operating=TAG))}.npy"


def fixed_point(c: connectome.Connectome, p: lif.Params, seeds: int = 6) -> np.ndarray:
    """The controller's landed distances for this wiring at this gain, from the cache when it
    exists; a run that does not converge leaves no fixed point and raises."""
    path = cache_path(c, p)
    if path.exists():
        d = np.load(path)
    else:
        d, history, converged = iterate(c, p, seeds)
        if not converged:
            msg = f"no fixed point at gain {p.gain:.4f} within {len(history)} iterations"
            raise ValueError(msg)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, d)
    lif.OPERATING[lif.operating_name(c, replace(p, operating=TAG))] = d
    return d


WITHHELD_HZ = {"MBON-a3": 12.0, "WL-L": 31.0}  # Hafez 2023, Turner-Evans 2017: never targets


def regulated_null(c: connectome.Connectome, name: str, p: lif.Params, seeds: int) -> connectome.Connectome:
    """`reflexes.NULLS[name]` rewired with seed 0, regulated to its own fixed point under the
    same constants and budget (cached); the gate runs its seeds on this one wiring."""
    import reflexes  # noqa: PLC0415 - the gate owns the nulls

    within = reflexes.NULLS[name]
    null = c.rewired(0, within=None if within is None else c.neurons[within])
    print(f"\n{name} null, wiring {null.key}: its own fixed point", flush=True)
    fixed_point(null, p, seeds)
    return null


def print_grid(c: connectome.Connectome, seeds: int) -> None:
    """9d's reduced fit: the controller at every grid gain, each converged fixed point summarised
    and run through the gate's checks on three seeds; the best objective is the candidate."""
    import reflexes  # noqa: PLC0415 - the gate owns the checks

    phys = physiological_gain(c)
    scores = {}
    for f in GRID:
        p = lif.Params(gain=f * phys)
        print(f"\ngain {p.gain:.4f}, {f} of the physiological", flush=True)
        try:
            print_fixed_point(c, p, seeds)
        except ValueError as e:
            print(f"  {e}")
            continue
        p = replace(p, operating=TAG)
        ms = []
        for seed in range(3):
            try:
                ms.append(reflexes.measure(c, p, seed))
            except OverflowError:
                print(f"  seed {seed}: a gate trial censored")
        if ms:
            reflexes.print_table(f"gate at gain {p.gain:.4f}", [reflexes.checks(m) for m in ms])
            reflexes.print_measured(ms)
            scores[p.gain] = float(np.mean([reflexes.objective(m) for m in ms]))
            print(f"  objective {scores[p.gain]:.3f} over {len(ms)} seeds", flush=True)
    if scores:
        best = min(scores, key=scores.get)
        print(f"\nbest objective {scores[best]:.3f} at gain {best:.4f}: the candidate for PARAMS")


def print_fixed_point(c: connectome.Connectome, p: lif.Params, seeds: int) -> None:
    """The controller to its fixed point (cached), then per family the target, the rate there,
    the landed distance beside the static one, and the withheld families' rates."""
    d = fixed_point(c, p, seeds)
    static = distances(c, p)
    goal = targets(c)
    r, censored = rates(c, replace(p, operating=TAG), seeds)
    print(f"\nfixed point at gain {p.gain:.4f}, {seeds} seeds, {censored} censored trials: rates over"
          " the mixture's unstimulated windows, distances the median")  # fmt: skip
    print(f"  {'family':>8s}{'n':>7s}{'target':>8s}{'Hz':>8s}{'d mV':>8s}{'static':>8s}  note")
    for name, idx in families(c).items():
        note = f"withheld, fly {WITHHELD_HZ[name]:.0f} Hz" if name in WITHHELD_HZ else ""
        print(f"  {name:>8s}{idx.size:7d}{goal[idx].mean():8.2f}{r[idx].mean():8.2f}"
              f"{np.median(d[idx]):8.2f}{np.median(static[idx]):8.2f}  {note}")  # fmt: skip
    moved = np.flatnonzero((lif.spontaneous(c) == 0) & (lif.by_family(c, lif.GRADED, 0.0) == 0))
    print(f"  regulated cells: {moved.size:,}, {r[moved].mean():.2f} Hz, d median "
          f"{np.median(d[moved]):.2f} mV, {(d[moved] <= BOUNDS_MV[0]).mean():.1%} at the lower "
          f"bound, {(d[moved] >= BOUNDS_MV[1]).mean():.1%} at the upper")  # fmt: skip


def perturb(c: connectome.Connectome, p: lif.Params, seeds: int) -> pd.DataFrame:
    """From the fixed point: APL over-activated for PERTURB_ITER iterations then released, and
    APL silenced for as many; the KC rate per iteration under each (Apostolopoulou and Lin 2020)."""
    d0 = fixed_point(c, p, seeds)
    apl = c.select(["APL"])
    rows = []
    over = replace(p, operating="perturb")
    forced = [Stimulus(apl, APL_HZ, 0.0, 1000.0)]

    def run(graph: connectome.Connectome, d: np.ndarray, label: str, extra: list) -> np.ndarray:
        for k in range(PERTURB_ITER):
            lif.OPERATING[lif.operating_name(graph, over)] = d
            trials = [(lif.Job(job.c, over, job.duration_ms, [*job.stimuli, *extra], job.seed), w)
                      for seed in range(seeds) for job, w in mixture(graph, over, seed)]  # fmt: skip
            got = parallel.run_many([job for job, _ in trials])
            total, seconds = np.zeros(c.n), 0.0
            for (_, windows), s in zip(trials, got, strict=True):
                span = sum(t1 - t0 for t0, t1 in windows) / 1000
                seconds += span
                for t0, t1 in windows:
                    total += np.bincount(s.neuron[(s.t_ms >= t0) & (s.t_ms < t1)], minlength=c.n)
            r = total / seconds
            kc = families(c)["KC"]
            rows.append((label, k, float(r[kc].mean()), float(d[kc].mean())))
            print(f"  {label} {k}: KC {r[kc].mean():.3f} Hz, d {d[kc].mean():.2f} mV", flush=True)
            d = step(d, r, targets(c))
        return d

    d = run(c, d0, "APL over-activated", forced)
    run(c, d, "released", [])
    run(c.silenced(apl), d0, "APL silenced", [])
    return pd.DataFrame(rows, columns=["arm", "iteration", "kc_hz", "kc_d_mv"])


def print_static(c: connectome.Connectome, seeds: int) -> None:
    """The gate's rest and sugar trials over the grid at the static read: the window decision."""
    import reflexes  # noqa: PLC0415 - the gate owns the trials

    phys = physiological_gain(c)
    fam = families(c)
    mn9 = c.select(reflexes.MN9)
    unforced = np.flatnonzero(lif.spontaneous(c) == 0)
    print(f"\nstatic read on the full graph, gains {GRID} x the physiological {phys:.4f}, "
          f"{seeds} seeds: rest, sugar 100 Hz and quiet trials")  # fmt: skip
    print(f"  {'gain':>8s}{'net Hz':>8s}{'PN':>7s}{'LN':>7s}{'KC':>7s}{'ring':>7s}{'DN':>7s}"
          f"{'MN9 sugar':>11s}{'return':>8s}{'censored':>9s}")  # fmt: skip
    for f in GRID:
        p = lif.Params(gain=f * phys)
        jobs = [t for seed in range(seeds) for t in (reflexes.trials(c, p, seed)[k] for k in (0, 1, 6))]
        got = parallel.run_many(jobs)
        rest, sugar, quiet = got[0::3], got[1::3], got[2::3]
        cen = sum(s.censored for s in got)
        hz = {name: np.mean([s.rate(idx, 0, REST_MS) for s in rest]) for name, idx in fam.items()}
        net = np.mean([s.rate(unforced, 0, REST_MS) for s in rest])
        mn9_hz = np.mean([s.rate(mn9, 250, 800) for s in sugar])
        back = np.mean([s.rate(unforced, 1700, 2000) for s in quiet]) - net
        print(f"  {p.gain:8.4f}{net:8.3f}{hz['PN']:7.2f}{hz['LN']:7.2f}{hz['KC']:7.2f}"
              f"{hz['ring']:7.2f}{hz['DN']:7.2f}{mn9_hz:11.2f}{back:8.3f}{cen:9d}", flush=True)  # fmt: skip


def main(seeds: int, mechanism: list[str] | None, static: bool, controller: bool, perturbation: bool, nulls: bool, grid: bool) -> int:  # noqa: FBT001, PLR0913 - flags
    t0 = time.perf_counter()
    c = connectome.load()
    if not (static or controller or perturbation or nulls or grid):
        print_local(c, seeds)
    phys = physiological_gain(c)
    for name in mechanism or ():
        for label, gain in (("the physiological gain", phys), ("a quarter of it", phys / 4)):
            print(f"\nBhandawat transform under {name} at {label}, {gain:.4f}")
            with routes(lif.ROUTES | MECHANISMS[name]):
                print_transform(transform(c, lif.Params(gain=gain), seeds))
    if static:
        print_static(c, seeds)
    if controller:
        print_fixed_point(c, lif.Params(gain=phys), seeds)
    if grid:
        print_grid(c, seeds)
    if perturbation:
        print(perturb(c, lif.Params(gain=phys), seeds).round(3).to_string(index=False))
    if nulls:
        import reflexes  # noqa: PLC0415 - the gate owns the nulls

        for name in reflexes.NULLS:
            regulated_null(c, name, lif.Params(gain=phys), seeds)
    print(f"\n{time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--transform", choices=list(MECHANISMS), action="append",
                    help="the Bhandawat prediction under this mechanism; repeatable")
    ap.add_argument("--static", action="store_true", help="9c's static read over the grid")
    ap.add_argument("--controller", action="store_true", help="run the controller to its fixed point")
    ap.add_argument("--perturb", action="store_true", help="the APL perturbation from the fixed point")
    ap.add_argument("--nulls", action="store_true", help="each of reflexes.NULLS regulated to its own fixed point")
    ap.add_argument("--grid", action="store_true", help="the controller at every grid gain, each fixed point through the gate")
    a = ap.parse_args()
    sys.exit(main(a.seeds, a.transform, a.static, a.controller, a.perturb, a.nulls, a.grid))
