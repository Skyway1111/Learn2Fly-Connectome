"""Step 1: the learning circuit before the rule, the gamma-4 outputs under a commanded KC cue."""

# Every constant, readout and arm below is recorded in research/learning/circuit-baseline.md,
# which also carries Hige 2015's protocol, the source of the timings.

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the protocol's constants, the circuit, the instruments and the runs share one home

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd

from learn2fly.build import build_mb_synapses
from learn2fly.core import connectome, lif, model_identity, parallel, session
from learn2fly.core.lif import Stimulus
from learn2fly.mushroom_body import kenyon
from learn2fly.olfaction import operating
from learn2fly.validation import reflexes

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

CUE_MS = 1000.0  # every constant below is Hige 2015's, per the module docstring
WINDOW_MS = 1400.0
ITI_MS = 25000.0
TRIALS = 5
PULSES, PULSE_MS, PULSE_HZ = 4, 1.0, 2.0
FORWARD_MS = 200.0
BACKWARD_MS = 500.0  # step 2's backward arm; step 1 runs none
UNPAIRED_MS = 10000.0  # the unpaired arm's first pulse this long after cue offset
HOLD_MV = lif.E_I  # the clamp hold: at E_I the read's GABA term is zero; Hige's -60 mV
SEEDS = 6
CUE_AT_MS = 2000.0  # cue onset inside a trial: a WINDOW_MS pre-cue baseline fits before it
TAIL_MS = 100.0  # a run ends this long after the window or the pulse train, whichever is later
# The forward train's end after cue onset, 1,701 ms: past the read window, as Hige's is.
TRAIN_MS = FORWARD_MS + (PULSES - 1) * 1000 / PULSE_HZ + PULSE_MS
# The outputs, MBON05 primary (Handler 2019's cell, a gamma-4-only dendrite); the gamma-4 DANs.
OUTPUTS = ("MBON05", "MBON21", "MBON29")
PRIMARY = "MBON05"
DANS = ("PAM08", "PAM07")
GAMMA4 = "g4"  # build_mb_synapses.COMPARTMENT_DANS' label for the DANS
CLASSES = ("g",)  # the cue's KC classes, kenyon.CLASSES' keys
SIDE = "R"  # the pattern's hemisphere; the other is the untrained-hemisphere control
PATTERN_SEED = 0  # the fixed order of the SIDE gamma KCs; a pattern is a prefix of it
FRACTIONS = (0.02, 0.05, 0.1, 0.2)  # of the SIDE gamma KCs
RATES_HZ = (20.0, 50.0, 100.0)
EFFICACY = (1.0, 0.5, 0.2, 0.1)  # uniform KC-to-output transmission via ROUTES: step 2's endpoint
OPTICAL_NS = (1.0, 2.0, 4.0, 8.0, 16.0)  # the light scan; the smallest firing every PAM once
PULSE_WINDOW_MS = 5.0  # a DAN spike this long after a pulse's onset is the pulse's
# A spike range is usable when the seed mean clears an 80% loss beyond a Poisson spread:
# 0.8 N > 2 sqrt(N) above N 6.25, with margin.
USABLE_SPIKES = 10.0
CANDIDATES = (0.1, 50.0)  # the largest pattern (fraction, Hz) a spike primary may come from
APL_LOADED_MOHM = 15.0  # the whole-cell loading control (apl-controls.md)
# The frozen protocol, named by `model_identity.print_identity(sub, p, settings=FROZEN)`;
# `main` reports DRIFT when the range scan would choose another pattern.
FROZEN = {
    "cue": {"cells": f"the {SIDE} gamma KCs' first 5% in PATTERN_SEED order", "fraction": 0.05,
            "hz": 20.0, "ms": CUE_MS, "modality": "commanded"},
    "reinforcement": {"types": DANS, "cells": f"every {SIDE}-projecting cell", "pulses": PULSES,
                      "pulse_ms": PULSE_MS, "hz": PULSE_HZ, "modality": "commanded"},
    "timing_ms": {"forward": FORWARD_MS, "backward": BACKWARD_MS, "unpaired": UNPAIRED_MS},
    "trials": {"iti_ms": ITI_MS, "cue_only": TRIALS, "cue_at_ms": CUE_AT_MS, "seeds": SEEDS},
    "readout": {"primary": "charge_pc", "window_ms": WINDOW_MS, "hold_mv": HOLD_MV},
    "outputs": OUTPUTS, "primary": PRIMARY,
}  # fmt: skip


class Circuit(NamedTuple):
    """The bounded mushroom body with the pattern side's cells named by their synapses."""

    sub: connectome.Connectome  # kenyon.mushroom_body's graph, one object for every launch
    kcs: np.ndarray  # the SIDE CLASSES KCs in PATTERN_SEED's order: a pattern is a prefix
    outputs: dict[str, int]  # type -> the cell with the most synapses from `kcs`
    controls: dict[str, int]  # type -> the cell with the most from the other side, the control
    dans: np.ndarray  # the DANS cells with more synapses onto `kcs` than onto the other side
    # per KC-to-output edge: edge, pre, post, role, weight, synapses, gL ones, one count per
    # build_mb_synapses.COMPARTMENTS entry
    plastic: pd.DataFrame


def circuit(
    c: connectome.Connectome, outputs: Sequence[str] = OUTPUTS, dans: Sequence[str] = DANS,
    classes: Sequence[str] = CLASSES, sub: connectome.Connectome | None = None,
) -> Circuit:  # fmt: skip
    """Targets by synaptic partners, never by soma side: an MBON's dendrite is contralateral."""
    # `sub` is kenyon.mushroom_body's graph when given, so several circuits share one object.
    if sub is None:
        sub, _, _ = kenyon.mushroom_body(c)
    cells = sub.select([t for k in classes for t in kenyon.CLASSES[k]])
    on_side = sub.neurons.somaSide.to_numpy()[cells] == SIDE
    mine, other = cells[on_side], cells[~on_side]
    kcs = mine[np.random.default_rng(PATTERN_SEED).permutation(mine.size)]
    from_mine, from_other = kenyon.inputs_from(sub, mine), kenyon.inputs_from(sub, other)
    out, controls = {}, {}
    for t in outputs:
        of_type = sub.select([t])
        out[t] = int(of_type[np.argmax(from_mine[of_type])])
        rest = of_type[of_type != out[t]]
        controls[t] = int(rest[np.argmax(from_other[rest])])
    dan = sub.select(list(dans))
    onto = np.array([[sub.synapses(np.array([i]), side) for side in (mine, other)] for i in dan])
    roles = {**dict.fromkeys(out.values(), "output"),
             **dict.fromkeys(controls.values(), "control")}  # fmt: skip
    return Circuit(sub, kcs, out, controls, dan[onto[:, 0] > onto[:, 1]], plastic(c, sub, roles))


def mb_synapses(
    c: connectome.Connectome, sub: connectome.Connectome, columns: Sequence[str]
) -> pd.DataFrame:
    """The synapse file's `columns` with `pre` and `post` as `sub`'s indices, -1 outside it."""
    syn = pd.read_parquet(build_mb_synapses.OUT, columns=["pre", "post", *columns])
    full, body = c.neurons.bodyId.to_numpy(), pd.Index(sub.neurons.bodyId)
    for k in ("pre", "post"):
        syn[k] = body.get_indexer(full[syn[k].to_numpy()])
    return syn


def plastic(
    c: connectome.Connectome, sub: connectome.Connectome, roles: dict[int, str]
) -> pd.DataFrame:
    """Per KC-to-`roles` edge of `sub`: index, ends, role, weight, synapses, gL, per compartment."""
    # `gl` is the fallback plastic set the compartment rule's miss leaves for MBON05
    # (research/learning/circuit-baseline.md); the compartment columns are the rule's own read.
    syn = mb_synapses(c, sub, ["neuropil", "compartment"])
    kc = (sub.neurons["class"] == "Kenyon_Cell").to_numpy()
    pre, post = syn.pre.to_numpy(), syn.post.to_numpy()
    keep = np.isin(post, list(roles)) & (pre >= 0) & kc[np.maximum(pre, 0)]
    compartment = syn.compartment.to_numpy()[keep]
    edges = pd.DataFrame({
        "pre": pre[keep], "post": post[keep],
        "gl": (syn.neuropil.to_numpy()[keep] == "gL").astype(int),
        **{k: (compartment == k).astype(int) for k in build_mb_synapses.COMPARTMENTS},
    })  # fmt: skip
    counts = {k: (k, "sum") for k in ("gl", *build_mb_synapses.COMPARTMENTS)}
    table = edges.groupby(["pre", "post"]).agg(synapses=("gl", "size"), **counts).reset_index()
    keys = sub.pre.astype(np.int64) * sub.n + sub.post  # sorted: the CSR is lexsorted
    edge = np.searchsorted(keys, table.pre.to_numpy(np.int64) * sub.n + table.post.to_numpy())
    table.insert(0, "edge", edge)
    table.insert(3, "role", table.post.map(roles))
    table.insert(4, "weight", np.abs(sub.weight[edge]))
    return table


def pattern(circ: Circuit, fraction: float) -> np.ndarray:
    return circ.kcs[: round(fraction * circ.kcs.size)]


def probed(circ: Circuit) -> list[tuple[str, str, int]]:
    """The probe rows in order: every output by type, then every control. `mbon` indexes it."""
    return ([(t, "output", i) for t, i in circ.outputs.items()]
            + [(t, "control", i) for t, i in circ.controls.items()])  # fmt: skip


def probe(circ: Circuit) -> list[int]:
    return [i for _, _, i in probed(circ)]


def commanded(cells: np.ndarray, hz: float, t0: float, ms: float = CUE_MS) -> Stimulus:
    """The cue: a Poisson raster on terminals, so the cells' rate is the commanded one."""
    return Stimulus(cells, hz, t0, t0 + ms)


def pulse_times(first: float) -> np.ndarray:
    """The PULSES onsets from `first` at PULSE_HZ."""
    return first + np.arange(PULSES) * 1000 / PULSE_HZ


def pulses(dans: np.ndarray, first: float, p: lif.Params) -> list[Stimulus]:
    """Commanded: one forced spike per DAN at each pulse's first step, over its own activity."""
    return [Stimulus(dans, p.force_rate(), t, t + p.dt, driven=True) for t in pulse_times(first)]


def optical(dans: np.ndarray, first: float, ns: float) -> list[Stimulus]:
    """Light: `ns` at E_E over each PULSE_MS pulse; the DAN keeps its threshold, firing or not."""
    return [Stimulus(dans, 0.0, t, t + PULSE_MS, conductance_ns=ns) for t in pulse_times(first)]


def mbon(  # noqa: PLR0913 - the record, the probe row, the cell, the window, the probe's origin
    s: lif.Spikes, k: int, cell: int, t0: float, origin: float, p: lif.Params,
    e_i: float | None = None,
) -> dict[str, float]:  # fmt: skip
    """Spikes over the window less the pre-window's; the charge at HOLD_MV; the mixed read."""
    # Charge is (ge + gs) times the driving force over the window in pC, the probe's conductances
    # ignoring the cell's own spikes; the mixed read takes the cell's own reversal `e_i`.
    a, width = p.steps(t0 - origin), p.steps(WINDOW_MS)
    if a < 0 or a + width > s.g.shape[2]:  # a truncated window reads a silently smaller charge
        msg = f"the {WINDOW_MS:g} ms window at {t0 - origin:g} ms is outside the trial's probe"
        raise ValueError(msg)
    g = s.g[k, :, a : a + width]
    clamp = lif.clamp_current(g, HOLD_MV, e_i)  # pA, inward negative
    idx = np.array([cell])
    return {
        "spikes": s.count(idx, t0, t0 + WINDOW_MS) - s.count(idx, t0 - WINDOW_MS, t0),
        "spikes_raw": s.count(idx, t0, t0 + WINDOW_MS),
        "charge_pc": float((g[0] + g[2]).sum() * (lif.E_E - HOLD_MV) * p.dt / 1000),
        "clamp_pc": float(-clamp.sum() * p.dt / 1000),
        "peak_pa": float(-clamp.min()),
        # the free cell beside the clamp read: what the APL shunt costs it (circuit-baseline.md)
        "gi_ns": float(g[1].mean()),
        "peak_mv": float(s.v[k, a : a + width].max()),
    }


def dan(
    records: Sequence[lif.Spikes], dans: np.ndarray, first: float | None, cue: float
) -> dict[str, float]:
    """Per pulse, the set's spikes per cell within PULSE_WINDOW_MS; its others in the window."""

    # The windows are disjoint on session time, so a trial split across launches sums its pieces.
    def count(t0: float, t1: float) -> int:
        return sum(s.count(dans, t0, t1) for s in records)

    starts = pulse_times(first) if first is not None else np.empty(0)
    per = [count(t, t + PULSE_WINDOW_MS) / dans.size for t in starts]
    end = cue + WINDOW_MS  # a pulse window is clipped to the read window, so the rest is >= 0
    inside = sum(count(t, min(t + PULSE_WINDOW_MS, end)) for t in starts if cue <= t < end)
    return {**{f"pulse{k + 1}": v for k, v in enumerate(per)},
            "dan_outside": count(cue, cue + WINDOW_MS) - inside}  # fmt: skip


def delivered(s: lif.Spikes, cells: np.ndarray, cue: float) -> float:
    """The pattern's rate in Hz per cell over the cue, the commanded rate as the raster drew it."""
    return s.rate(cells, cue, cue + CUE_MS)


def read(  # noqa: PLR0913 - the record, its window, and the labels the caller hangs on it
    circ: Circuit, s: lif.Spikes, cue: float, origin: float, p: lif.Params, *,
    censored: bool | None = None, **key: object,
) -> list[dict]:  # fmt: skip
    """One row per output and control: `key`'s labels, the readouts, the censor flag."""
    # `censored` overrides the record's flag where the caller knows more: the protocol's
    # trial spans two launches, and either one censoring makes the whole trial partial.
    flag = s.censored if censored is None else censored
    e_i = lif.by_family(circ.sub, lif.E_I_FAMILY, lif.E_I)  # each probed cell's own reversal
    return [
        {**key, "output": t, "role": role, **mbon(s, k, i, cue, origin, p, float(e_i[i])),
         "censored": flag}
        for k, (t, role, i) in enumerate(probed(circ))
    ]  # fmt: skip


def duration() -> float:
    """A run long enough for the read window and the forward pulse train, which outlasts it."""
    return CUE_AT_MS + max(WINDOW_MS, TRAIN_MS) + TAIL_MS


def cue_jobs(circ: Circuit, p: lif.Params, seeds: int, f: float, hz: float) -> list[lif.Job]:
    """One cue-only trial per seed on the circuit, the outputs and the controls probed."""
    stimuli = [commanded(pattern(circ, f), hz, CUE_AT_MS)]
    return [lif.Job(circ.sub, p, duration(), stimuli, seed, probe(circ)) for seed in range(seeds)]


def calibrate_dans(circ: Circuit, p: lif.Params, seeds: int) -> pd.DataFrame:
    """Both modalities on the frozen cue: spikes per DAN per pulse per light level, commanded."""
    cue = CUE_AT_MS
    jobs, keys = [], []
    for job in cue_jobs(circ, p, seeds, FROZEN["cue"]["fraction"], FROZEN["cue"]["hz"]):
        for ns in OPTICAL_NS:
            light = optical(circ.dans, cue + FORWARD_MS, ns)
            jobs.append(job._replace(stimuli=[*job.stimuli, *light], probe=()))
            keys.append(("optical", ns, job.seed))
        forced = pulses(circ.dans, cue + FORWARD_MS, p)
        jobs.append(job._replace(stimuli=[*job.stimuli, *forced], probe=()))
        keys.append(("commanded", np.nan, job.seed))
    rows = []
    for (modality, ns, seed), s in zip(keys, parallel.run_many(jobs), strict=True):
        rows.append({"modality": modality, "ns": ns, "seed": seed, "censored": s.censored,
                     **dan([s], circ.dans, cue + FORWARD_MS, cue)})  # fmt: skip
    return pd.DataFrame(rows)


def range_scan(circ: Circuit, p: lif.Params, seeds: int) -> pd.DataFrame:
    """Every FRACTIONS by RATES_HZ pattern on a cue-only trial, one launch, per seed and output."""
    cue = CUE_AT_MS
    jobs, keys = [], []
    for f in FRACTIONS:
        for hz in RATES_HZ:
            jobs += cue_jobs(circ, p, seeds, f, hz)
            keys += [(f, hz, seed) for seed in range(seeds)]
    rows = []
    for (f, hz, seed), s in zip(keys, parallel.run_many(jobs), strict=True):
        rows += read(circ, s, cue, 0.0, p, modality="commanded", fraction=f, hz=hz, seed=seed,
                     delivered_hz=delivered(s, pattern(circ, f), cue),
                     **dan([s], circ.dans, None, cue))  # fmt: skip
    return pd.DataFrame(rows)


def choose(scan: pd.DataFrame) -> tuple[float, float, str]:
    """The smallest pattern with a usable PRIMARY spike range within CANDIDATES, else FROZEN's."""
    primary = scan[(scan.output == PRIMARY) & (scan.role == "output") & ~scan.censored]
    mean = primary.groupby(["fraction", "hz"]).spikes.mean()
    usable = mean[(mean >= USABLE_SPIKES) & (mean.index.get_level_values(0) <= CANDIDATES[0])
                  & (mean.index.get_level_values(1) <= CANDIDATES[1])]  # fmt: skip
    if len(usable):
        f, hz = min(usable.index, key=lambda k: k[0] * k[1])
        return f, hz, "spikes"
    return FROZEN["cue"]["fraction"], FROZEN["cue"]["hz"], "charge_pc"


def efficacy_scan(circ: Circuit, p: lif.Params, seeds: int, f: float, hz: float) -> pd.DataFrame:
    """The cue at each EFFICACY level of every KC-to-output route, one launch per level."""
    rows = []
    for level in EFFICACY:
        table = {(("class", "Kenyon_Cell"), ("type", t)): (level, 0.0) for t in OUTPUTS}
        with operating.routes(lif.ROUTES | table):
            model_identity.print_identity(circ.sub, p, settings={**FROZEN, "efficacy": level})
            got = parallel.run_many(cue_jobs(circ, p, seeds, f, hz))
        for seed, s in enumerate(got):
            rows += read(circ, s, CUE_AT_MS, 0.0, p, modality="commanded", efficacy=level,
                         seed=seed)  # fmt: skip
    return pd.DataFrame(rows)


@contextlib.contextmanager
def resistance(key: tuple, mohm: float | None) -> Iterator[None]:
    """`lif.R_IN` with `key`'s family at `mohm` for the block, named by its value; None: as is."""
    kept = lif.R_IN
    if mohm is not None:
        lif.R_IN = kept | {key[-1]: (key, mohm)}
    try:
        yield
    finally:
        lif.R_IN = kept


def apl_resistance(mohm: float | None) -> contextlib.AbstractContextManager[None]:
    """`lif.R_IN`'s APL row at `mohm` for the block, the loading control's cell; None: as is."""
    return resistance(lif.R_IN["APL"][0], mohm)


def apl_rows(
    circ: Circuit, p: lif.Params, seeds: int, patterns: Sequence[tuple[float, float]]
) -> pd.DataFrame:
    """Each pattern with the reference APL, APL silenced, and the APL_LOADED_MOHM whole cell."""
    apl = circ.sub.select(["APL"])
    arms = (("reference", circ.sub, None), ("silenced", circ.sub.silenced(apl), None),
            (f"{APL_LOADED_MOHM:g} MOhm", circ.sub, APL_LOADED_MOHM))  # fmt: skip
    rows = []
    for label, graph, mohm in arms:
        with apl_resistance(mohm):
            model_identity.print_identity(graph, p, settings={**FROZEN, "apl": label})
            jobs = [j._replace(c=graph) for f, hz in patterns
                    for j in cue_jobs(circ, p, seeds, f, hz)]  # fmt: skip
            got = parallel.run_many(jobs)
        keys = [(f, hz, seed) for f, hz in patterns for seed in range(seeds)]
        for (f, hz, seed), s in zip(keys, got, strict=True):
            rows += read(circ, s, CUE_AT_MS, 0.0, p, modality="commanded", apl=label, fraction=f,
                         hz=hz, seed=seed)  # fmt: skip
    return pd.DataFrame(rows)


def within(stimuli: Sequence[Stimulus], t0: float, t1: float) -> list[Stimulus]:
    """Those of `stimuli` starting inside [t0, t1), on that segment's clock."""
    inside = [s for s in stimuli if t0 <= s.t0_ms < t1]
    if any(s.t1_ms > t1 for s in inside):  # a straddling window loses its tail in both segments
        msg = f"a stimulus crosses the segment boundary at {t1:g} ms"
        raise ValueError(msg)
    return [replace(s, t0_ms=s.t0_ms - t0, t1_ms=s.t1_ms - t0) for s in inside]


def protocol(circ: Circuit, p: lif.Params, seeds: int, f: float, hz: float) -> pd.DataFrame:
    """TRIALS cue-only trials, a snapshot, then the paired and the unpaired arm as branches."""
    # The arms share the Kenyon-cell raster, and each trial runs as a probed head then the
    # rest of the interval unprobed (research/learning/circuit-baseline.md).
    brain = session.Session(circ.sub, p, range(seeds))
    cells, cue, head = pattern(circ, f), CUE_AT_MS, duration()
    rows = []

    def trial(arm: str, k: int, first: float | None) -> bool:
        """The trial's rows; True when a launch censored, which leaves the session dead."""
        origin = brain.t_ms
        stimuli = [commanded(cells, hz, cue)]
        if first is not None:
            stimuli += pulses(circ.dans, first, p)
            steps = ", ".join(str(p.steps(t - cue)) for t in pulse_times(first))
            print(f"  {arm}: {circ.dans.size} DANs forced once at steps {steps} after cue onset")
        got = brain.run(head, within(stimuli, 0.0, head), probe=probe(circ))
        # The head's censor kills the session, so the interval cannot run and its pulses,
        # the unpaired arm's among them, never land; the arm is recorded censored instead.
        interval = within(stimuli, head, ITI_MS)
        rest = [None] * seeds if got[0].censored else brain.run(ITI_MS - head, interval)
        for seed, (s, tail) in enumerate(zip(got, rest, strict=True)):
            records = [s] if tail is None else [s, tail]
            timing = dan(records, circ.dans, None if first is None else origin + first,
                         origin + cue)  # fmt: skip
            rows.extend(read(circ, s, origin + cue, origin, p, modality="commanded", arm=arm,
                             trial=k, seed=seed, censored=any(r.censored for r in records),
                             delivered_hz=delivered(s, cells, origin + cue), **timing))  # fmt: skip
        return got[0].censored or any(s.censored for s in rest if s is not None)

    for k in range(TRIALS):
        if trial("cue", k, None):  # the session is dead, and no snapshot precedes the censor
            print(f"  cue trial {k} censored: no snapshot precedes it, so the protocol stops")
            return pd.DataFrame(rows)
    snap = brain.snapshot()
    for arm, first in (("paired", cue + FORWARD_MS), ("unpaired", cue + CUE_MS + UNPAIRED_MS)):
        if trial(arm, TRIALS, first):
            print(f"  {arm} censored: the arm's rows carry the flag and the snapshot restores")
        brain.restore(snap)
    return pd.DataFrame(rows)


def summary(
    df: pd.DataFrame, by: list[str], columns: tuple[str, ...] = ("spikes", "charge_pc", "peak_pa")
) -> str:
    """Per `by` group and output role: the seed mean and sd of `columns`, the censored count."""
    out = df.groupby([*by, "role", "output"])[list(columns)].agg(["mean", "std"])
    out[("censored", "n")] = df.groupby([*by, "role", "output"]).censored.sum()
    return "  " + out.round(3).to_string().replace("\n", "\n  ")


def table(df: pd.DataFrame, by: list[str], columns: list[str], decimals: int = 3) -> str:
    """The seed mean of `columns` per `by` group, indented for the report."""
    return "  " + df.groupby(by, dropna=False)[columns].mean().round(decimals).to_string().replace(
        "\n", "\n  "
    )


def print_census(circ: Circuit) -> None:
    n = circ.sub.neurons
    print(f"the pattern: {circ.kcs.size} {SIDE} gamma KCs of "
          f"{circ.sub.select(kenyon.CLASSES['g']).size} in PATTERN_SEED {PATTERN_SEED} order; a "
          "fraction is a prefix")  # fmt: skip
    from_mine = kenyon.inputs_from(circ.sub, circ.kcs)
    r = lif.resistance(circ.sub)
    for t in OUTPUTS:
        cell, other = circ.outputs[t], circ.controls[t]
        print(f"  {t}: output cell {cell} (soma {n.somaSide.iloc[cell]}) with "
              f"{from_mine[cell]:,.0f} synapses from the pattern side against "
              f"{from_mine[other]:,.0f} onto the control (soma {n.somaSide.iloc[other]}); R "
              f"{r[cell]:.2f} GOhm")  # fmt: skip
    print(f"  DANs: {dict(n.type.iloc[circ.dans].value_counts())} with more synapses onto the "
          f"pattern side than the other, somas "
          f"{dict(n.somaSide.iloc[circ.dans].value_counts())}")  # fmt: skip
    t = circ.plastic
    agree = (t.synapses == t.weight).mean()
    print(f"  plastic set: {len(t)} KC-to-output edges, {t.synapses.sum():,} synapses, weight "
          f"equal to the synapse count on {agree:.1%} of edges")  # fmt: skip
    for (role, post), g in t.groupby(["role", "post"]):
        g4 = g[GAMMA4]
        print(f"    {role} {n.type.iloc[post]} cell {post}: {len(g)} edges, {g.synapses.sum():,} "
              f"synapses, {g.gl.sum():,} in gL ({g.gl.sum() / g.synapses.sum():.1%}), "
              f"{g4.sum():,} in {GAMMA4} ({g4.sum() / max(g.gl.sum(), 1):.1%} of the gL "
              f"ones), {(g4 > 0).sum()} edges with a {GAMMA4} synapse")  # fmt: skip


def main(seeds: int = SEEDS) -> int:
    """Nonzero if the frozen protocol censored or the range scan would re-pin FROZEN's pattern."""
    t0 = time.perf_counter()
    c = connectome.load()
    p = reflexes.PARAMS
    circ = circuit(c)
    print_census(circ)
    model_identity.print_identity(circ.sub, p, settings=FROZEN)
    cal = calibrate_dans(circ, p, seeds)
    pulse_cols = [f"pulse{k + 1}" for k in range(PULSES)]
    print(f"\nDAN modality calibration on the frozen cue: spikes per DAN per pulse "
          f"({PULSE_WINDOW_MS:g} ms windows), the set's other spikes in the cue window, seed "
          "mean")  # fmt: skip
    print(table(cal, ["modality", "ns"], [*pulse_cols, "dan_outside", "censored"]))
    scan = range_scan(circ, p, seeds)
    print(f"\nrange scan, {WINDOW_MS:g} ms window from cue onset, {seeds} seeds:")
    print(summary(scan, ["fraction", "hz"]))
    print("  delivered Hz per pattern cell and DAN spikes in the window, seed mean:")
    print(table(scan[scan.role == "output"], ["fraction", "hz"], ["delivered_hz", "dan_outside"]))
    f, hz, primary = choose(scan)
    frozen = (FROZEN["cue"]["fraction"], FROZEN["cue"]["hz"], FROZEN["readout"]["primary"])
    pinned = (f, hz, primary) == frozen
    print(f"\nthe chosen pattern: {f:.0%} at {hz:g} Hz with {primary} primary; FROZEN {frozen}: "
          f"{'pins match' if pinned else 'DRIFT: re-pin FROZEN'}")  # fmt: skip
    eff = efficacy_scan(circ, p, seeds, *frozen[:2])
    print("\nefficacy scan at the frozen pattern, ROUTES rows on every KC-to-output edge:")
    print(summary(eff, ["efficacy"]))
    top = (FRACTIONS[-1], RATES_HZ[-1])
    apl = apl_rows(circ, p, seeds, [frozen[:2], top])
    print(f"\nAPL rows at the frozen pattern and at {top[0]:.0%} of the KCs at {top[1]:g} Hz, "
          "where the outputs reach threshold:")  # fmt: skip
    print(summary(apl, ["fraction", "hz", "apl"], ("spikes", "charge_pc", "peak_mv", "gi_ns")))
    print(f"\nthe frozen protocol: {seeds} brains in lockstep, {ITI_MS / 1000:g} s trials")
    prot = protocol(circ, p, seeds, *frozen[:2])
    print(summary(prot, ["arm", "trial"]))
    print("  DAN spikes per pulse and outside the pulses, the delivered cue, seed mean:")
    primary_rows = prot[(prot.role == "output") & (prot.output == PRIMARY)]
    print(table(primary_rows, ["arm", "trial"], [*pulse_cols, "dan_outside", "delivered_hz"]))
    ok = report_protocol(prot, eff, frozen[2])
    print(f"\n{time.perf_counter() - t0:.0f}s")
    return 0 if ok and pinned else 1


def report_protocol(prot: pd.DataFrame, eff: pd.DataFrame, primary: str) -> bool:
    """The trial spread, the trend, paired against unpaired, and the 0.2 level's separation."""
    out = prot[(prot.role == "output") & (prot.output == PRIMARY)]
    cue = out[out.arm == "cue"].groupby("trial")[primary].mean()
    cv = float(cue.std() / cue.mean()) if cue.mean() else np.nan
    fit = np.polyfit(cue.index, cue.to_numpy(), 1)[0] if len(cue) > 1 else np.nan
    slope = float(fit / cue.mean()) if cue.mean() else np.nan
    per_seed = out[out.arm == "cue"].groupby("seed")[primary].agg(["mean", "std"])
    seed_cv = float((per_seed["std"] / per_seed["mean"]).mean())
    arms = {arm: out[out.arm == arm].set_index("seed") for arm in ("paired", "unpaired")}
    same = all((arms["paired"][k] == arms["unpaired"][k]).all() for k in ("spikes", "charge_pc"))
    controls = prot[prot.role == "control"]
    level = eff[(eff.role == "output") & (eff.output == PRIMARY)].groupby("efficacy")[primary]
    one, fifth = level.mean().get(1.0, np.nan), level.mean().get(0.2, np.nan)
    spread = float(level.std().get(1.0, np.nan))
    separated = bool(one - fifth > 2 * spread)
    print(f"\n{PRIMARY} {primary} over the {TRIALS} cue-only trials: trial CV of the seed mean "
          f"{cv:.3f}, trend {slope:+.3f} per trial, per-seed CV {seed_cv:.3f}; paired equal to "
          f"unpaired on spikes and charge: {same}; the untrained side's spikes "
          f"{controls.spikes.sum():.0f} and charge {controls.charge_pc.abs().max():.3g} pC at "
          f"most; efficacy 0.2 against 1: {fifth:.3g} against {one:.3g} +- {spread:.3g}, "
          f"separated: {separated}; censored {int(prot.censored.sum())}")  # fmt: skip
    return same and separated and not prot.censored.any()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    sys.exit(main(ap.parse_args().seeds))
