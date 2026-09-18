"""Interference and selective writing on the silent background: A, B, reversal, the gate."""

# The record is research/learning/interference.md, the plan
# docs/plans/2026-09-16-interference.md.

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the cue seam, the protocol and the report's blocks share one home

from __future__ import annotations

import argparse
import sys
import time
import traceback
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from scipy import optimize

from learn2fly.core import connectome, lif, parallel
from learn2fly.learning import conditioning, learning, plasticity
from learn2fly.learning.conditioning import FORWARD_MS, GAMMA4, PRIMARY
from learn2fly.learning.plasticity import Rule
from learn2fly.validation import reflexes

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from learn2fly.core.lif import Params, Stimulus

SEEDS = learning.SEEDS
OVERLAPS = (0.0, 1 / 3, 2 / 3)  # of B's cells shared with A's: 0, Hige's CS- and 2/3
REVERSAL_MS = -1200.0  # learning.reversal_block's convention: the potentiating arm
# Unintended KCs through the trial. Turner 2008 and Honegger 2011 put a weak responder at one
# to two spikes on a fifth to two fifths of trials over a 1 s cue (research/learning/gate.md).
# Step 5 ran this axis at 2.0 with no source; its record keeps that rate.
WEAK_HZ = 0.5
WEAK_SWEEP = (0.5, 2.0, 5.0)  # the roadmap's declared sensitivity around it
GROUPS = ("a_only", "shared", "b_only", "untouched")
BRANCH_TOL = 0.05  # of A's change: how far B's may sit from its shared share of it
# The gate's constants, all assumptions: Manoim Wolkovitz 2026 Fig 3A pins only a 2.85-fold
# EC50 shift and fits no Boltzmann; 1.0 cannot be matched at all (the record has the reason).
GATE_A, GATE_N = 0.9, 2.0
GATE_K = 7.0  # midway between an isolated spike's calcium trace 1.0 and the cue's 13.0
ARMS = {
    "absent": {},
    "constant": {"gate_a": GATE_A, "gate_k": GATE_K, "gate_n": 0.0},
    "voltage": {"gate_a": GATE_A, "gate_k": GATE_K, "gate_n": GATE_N},
}
ARM_PAIR = ("absent matched", "constant matched")  # plan row 7's bound compares these two
DENSE = 0.20  # the dense-code control's cue fraction against learning.FRACTION's 0.05
EXACT = 1e-9  # the constant arm's matched scalar against 1 / (1 - gate_a)
IDENTICAL = 1e-12  # that arm's strengths against the absent arm's, the match's own test


class Cue(NamedTuple):
    """A named stimulus a trial delivers, with the KC set its read and its grouping use."""

    name: str
    cells: np.ndarray
    # the cue alone on the trial's clock, (t0, params, cue_ms); the runner adds the DAN shot
    build: Callable[[float, Params, float | None], list[Stimulus]]

    @property
    def key(self) -> bytes:
        return self.cells.tobytes()


def commanded(name: str, cells: np.ndarray, geometry: learning.Geometry) -> Cue:
    """The frozen protocol's cue: a Poisson raster on the KC terminals at the shot's rate."""
    return Cue(
        name,
        cells,
        lambda t0, _p, ms: [conditioning.commanded(cells, geometry.hz, t0, ms or geometry.cue_ms)],
    )


def patterns(circ: conditioning.Circuit, overlap: float,
             fraction: float = learning.FRACTION) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """A and a same-size B sharing `overlap` of A's cells: `learning.cs_minus` at any overlap."""
    a = conditioning.pattern(circ, fraction)
    return a, learning.cs_minus(circ, a, overlap)


class Runner(learning.Runner):
    """learning.Runner with the cue built by a Cue and a weak background on unintended KCs."""

    def __init__(self, *args: object, cues: Sequence[Cue], weak_hz: float = 0.0,
                 weak_cells: np.ndarray | None = None, **kw: object) -> None:  # fmt: skip
        super().__init__(*args, **kw)
        self.cues = {cue.key: cue for cue in cues}
        self.weak_hz, self.weak_cells = weak_hz, weak_cells
        self.tonic = weak_hz > 0  # `trial` calls `background` per segment only under this

    def cue_stimuli(  # noqa: PLR0913 - the base signature, which this overrides
        self, cells: np.ndarray, dans: np.ndarray, geometry: learning.Geometry, cue_at: float,
        isi: float | None, p: Params, cue_ms: float | None = None,
    ) -> list[Stimulus]:  # fmt: skip
        """The Cue keyed by `cells`, then the frozen DAN shot, whatever the cue is."""
        out = list(self.cues[cells.tobytes()].build(cue_at, p, cue_ms))
        if isi is not None:
            out += super().cue_stimuli(cells, dans, geometry, cue_at, isi, p, cue_ms)[1:]
        return out

    def background(self, comp: plasticity.Compartments, n: int, ms: float,  # noqa: ARG002 - the base takes it
                   stims: Sequence[Stimulus] = ()) -> list[Stimulus]:  # fmt: skip
        """Poisson spikes at `weak_hz` on the unintended KCs for this segment."""
        rates = np.zeros(n)
        rates[self.weak_cells] = self.weak_hz
        return [replace(s, driven=True) for s in lif.background(rates, stims, ms)] + list(stims)


def prepared(  # noqa: PLR0913 - the block's circuit, rule, cues, background and its pre reads
    circ: conditioning.Circuit, p: Params, seeds: int, rule: Rule, cues: Sequence[Cue],
    block: str, weak_hz: float = 0.0, geometry: learning.Geometry = learning.RECORD,
    pre: int = learning.PRE,
) -> Runner:  # fmt: skip
    """A runner after `pre` cue-only reads of every cue, its snapshot taken for the branches."""
    weak = np.setdiff1d(circ.kcs, np.concatenate([cue.cells for cue in cues]))
    runner = Runner(circ, p, seeds, rule, cues[0].cells, circ.dans, geometry, block,
                    cues=cues, weak_hz=weak_hz, weak_cells=weak)  # fmt: skip
    for _ in range(pre):
        for cue in cues:
            runner.trial("pre", "pre", cells=cue.cells, pattern=cue.name)
    runner.mark()
    return runner


def groups(circ: conditioning.Circuit, a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
    """Per plastic edge onto the primary output, which of the four cell groups its KC is in."""
    table = circ.plastic
    pre = table.pre.to_numpy()
    onto = table.post.to_numpy() == circ.outputs[PRIMARY]
    in_a, in_b = np.isin(pre, a), np.isin(pre, b)
    return {"a_only": onto & in_a & ~in_b, "shared": onto & in_a & in_b,
            "b_only": onto & ~in_a & in_b, "untouched": onto & ~in_a & ~in_b}  # fmt: skip


def weights(circ: conditioning.Circuit, a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Each group's gamma-4 synapses onto the primary, the weights every group mean uses."""
    g4 = circ.plastic[GAMMA4].to_numpy()
    return {name: float(g4[sel].sum()) for name, sel in groups(circ, a, b).items()}


def shared_share(circ: conditioning.Circuit, a: np.ndarray, b: np.ndarray) -> float:
    """Of B's read onto the primary, the synapse-weighted share carried by cells A also drives."""
    w = weights(circ, a, b)
    total = w["shared"] + w["b_only"]
    return w["shared"] / total if total else 0.0


def written(  # the rule, its start, the circuit, the two patterns and the row labels
    rule: Rule, before: np.ndarray, circ: conditioning.Circuit, a: np.ndarray, b: np.ndarray,
    **key: object,
) -> pd.DataFrame:  # fmt: skip
    """Per group and compartment: the synapse-weighted labelled strength and what it moved."""
    table, rows = circ.plastic, []
    for group, sel in groups(circ, a, b).items():
        for col, name in enumerate(plasticity.COMPARTMENTS):
            weight = table[name].to_numpy()[sel]
            if not weight.sum():
                continue
            now = np.average(rule.w[:, sel, col], axis=1, weights=weight)
            was = np.average(before[:, sel, col], axis=1, weights=weight)
            rows.append({**key, "group": group, "compartment": name, "edges": int(sel.sum()),
                         "synapses": int(weight.sum()), "w_before": float(was.mean()),
                         "w_after": float(now.mean()), "change": float((now - was).mean()),
                         "moved": int((rule.w[:, sel, col]
                                       != before[:, sel, col]).sum())})  # fmt: skip
    return pd.DataFrame(rows)


def train(  # noqa: PLR0913 - the graph, the circuit, the brains, the cues and the protocol
    graph: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    cues: Sequence[Cue], *, rule: dict | None = None, reverse: bool = True,
    weak_hz: float = 0.0, geometry: learning.Geometry = learning.RECORD, block: str = "train",
    isi: float = FORWARD_MS, reversal_ms: float = REVERSAL_MS, pre: int = learning.PRE,
) -> tuple[Runner, pd.DataFrame]:  # fmt: skip
    """Learn cues[0] then cues[1], optionally reverse the first, reading both at every stage."""
    # Returns the runner, whose `brain` is the session and `frame()` the trial reads, and the
    # strength changes per stage, group and compartment. Step 6 passes odour-driven Cues here.
    a, b = cues[0], cues[1]
    r = Rule.new(learning.comps(graph, circ), seeds, "wt", rule or plasticity.RULE)
    runner = prepared(circ, p, seeds, r, cues, block, weak_hz, geometry, pre)
    stages = [("learn_a", a, isi), ("learn_b", b, isi)]
    if reverse:
        stages.append(("reverse_a", a, reversal_ms))
    out = []
    for stage, cue, at in stages:
        start = runner.brain.rule.w.copy()
        runner.trial(stage, "pairing", at, cells=cue.cells, fine=True, pattern=cue.name)
        out.append(written(runner.brain.rule, start, circ, a.cells, b.cells, stage=stage))
        for other in cues:  # both cues are read after every stage, from the same session
            runner.trial(stage, "post", cells=other.cells, pattern=other.name)
    return runner, pd.concat(out, ignore_index=True)


# The matched-acquisition scalar, off the card: one KC through learning.OneKC.


def acquisition(rule: dict, scale: float = 1.0) -> float:
    """The one-KC toy's cued g4 strength after the frozen pairing under `rule` at `scale` gains."""
    kc = learning.OneKC({**rule, "eta_a": rule["eta_a"] * scale, "eta_e": rule["eta_e"] * scale})
    return kc.strength(FORWARD_MS, learning.RECORD)


def matched(rule: dict, target: float) -> float:
    """The scalar on both gains putting the toy's acquisition at `target`."""
    # A gate only weakens the write, so the scalar is at least one and the depression at large
    # gains carries the strength below any target: the bracket is [1, e^4].
    solved = optimize.brentq(
        lambda log_s: np.log(acquisition(rule, np.exp(log_s)) / target), 0.0, 4.0, xtol=1e-14
    )
    return float(np.exp(solved))


def arm_rule(arm: str, *, match: bool, k_half: float = GATE_K) -> tuple[dict, float]:
    """The arm's rule dict and its matching scalar; the absent arm is `plasticity.RULE`."""
    gate = dict(ARMS[arm])
    if gate:
        gate["gate_k"] = k_half
    rule = {**plasticity.RULE, **gate}
    scale = matched(rule, acquisition(plasticity.RULE)) if match and gate else 1.0
    return {**rule, "eta_a": rule["eta_a"] * scale, "eta_e": rule["eta_e"] * scale}, scale


# The gate as a rule form (docs/plans/2026-09-16-gate.md): the off-target write on the one-KC
# toy, and the (gate_n, gate_k) sensitivity around the roadmap's steep gate. Both off the card.

WEAK_LEAD, WEAK_READ, WEAK_DRAWS = 7000.0, 10000.0, 48
# (gate_n, gate_k) at ceiling 1.0: the roadmap's half-point 7, the two pins' admissible band
# below it, and its edge. Handler's -1.2 s pin fires its burst while the cued trace is still
# zero, so a half-point near the cue's own peak refits at no gains (research/learning/gate.md).
GATE_CROSS = ((8.0, 3.0), (4.0, 3.0), (12.0, 3.0), (8.0, 2.0), (8.0, 4.0), (8.0, 5.0), (8.0, 7.0))
GATE_FORMS = {"absent": {}} | {
    f"a 1 n {n:g} k {k:g}": {"gate_a": 1.0, "gate_n": n, "gate_k": k} for n, k in GATE_CROSS
}
# The roadmap's second branch: a form change on the potentiation arm. Step 4's candidate c is
# the one the rule already carries, a cooperative read of dopamine, beside the gate and alone.
STEEP = GATE_FORMS["a 1 n 8 k 3"]  # the steepest form the two pins admit
GATE_FORMS |= {
    "n 8 k 3, read n 2 K 0.5": {**STEEP, "n_hill": 2.0, "k_hill": 0.5},
    "n 8 k 3, read n 2 K 1": {**STEEP, "n_hill": 2.0, "k_hill": 1.0},
    "n 8 k 3, read n 3 K 1.5": {**STEEP, "n_hill": 3.0, "k_hill": 1.5},
    "read n 2 K 1, no gate": {"n_hill": 2.0, "k_hill": 1.0},
}
CANDIDATE_B = {"tau_k": learning.SCAN_K, **learning.clearance(100.0)}  # the spec `RULE` carries
OFF_TARGET = 1.0  # the declared bound on |weak change| over |cued change| at WEAK_HZ


def off_target(rule: dict, hz: float, draws: int = WEAK_DRAWS) -> float:
    """The one-KC toy's mean log strength change in a cell firing Poisson at `hz` through the
    frozen forward pairing's trial: the write no cue intended."""
    kc = learning.OneKC(rule)
    pulses = kc.pulses(WEAK_LEAD + FORWARD_MS, learning.RECORD)
    end = WEAK_LEAD + WEAK_READ
    out = []
    for draw in range(draws):
        rng = np.random.default_rng(draw)
        spikes = [(float(t), 0) for t in np.sort(rng.uniform(0, end, rng.poisson(hz * end / 1000)))]
        out.append(np.log(kc.run(sorted(spikes + pulses), [end])[0, 0]))
    return float(np.mean(out))


VOLTAGE_CELLS, VOLTAGE_MS, VOLTAGE_CUE_AT = 20, 1400.0, 200.0
# The scope limit on the voltage form's verdict: a commanded cue forces KC terminals and drives
# no synapse, so `v - v_rest` is zero on this instrument whatever the receptor would read.
VOLTAGE_SCOPE = (
    "voltage form: a commanded cue delivers no depolarization, so no instrument here "
    "can decide it; its test is an odour-driven cue (research/learning/gate.md)"
)


def voltage_probe(circ: conditioning.Circuit, p: Params) -> pd.DataFrame:
    """Each probed KC's membrane against rest under the commanded cue: the voltage gate's read."""
    # `conditioning.commanded` forces the cue on KC terminals and drives no synapse, so this is
    # what a voltage gate could see on the deciding instrument (gate.md "The voltage form").
    cue = learning.cue_cells(circ)
    weak = np.setdiff1d(circ.kcs, cue)
    probe = np.concatenate([cue[:VOLTAGE_CELLS], weak[:VOLTAGE_CELLS]])
    rest = lif.rules(circ.sub, p)["v_rest"][probe]
    stims = [conditioning.commanded(cue, learning.RECORD.hz, VOLTAGE_CUE_AT,
                                    learning.RECORD.cue_ms)]  # fmt: skip
    rates = np.zeros(circ.sub.n)
    rates[weak] = WEAK_HZ
    stims += [replace(s, driven=True) for s in lif.background(rates, stims, VOLTAGE_MS)]
    record = lif.simulate(circ.sub, p, stims, VOLTAGE_MS, 0.0, 0, probe=probe)
    rows = []
    for name, sel in (("cued", slice(0, VOLTAGE_CELLS)), ("weak", slice(VOLTAGE_CELLS, None))):
        d = record.v[sel] - rest[sel, None]
        rows.append({"cells": name, "kcs": int(d.shape[0]),
                     "spikes": int(np.isin(record.neuron, probe[sel]).sum()),
                     "max_mv": float(d.max()), "mean_mv": float(d.mean()),
                     "min_mv": float(d.min()), "steps_above_rest": int((d > 0).sum()),
                     "steps": int(d.size)})  # fmt: skip
    return pd.DataFrame(rows)


def gate_forms(forms: dict[str, dict] = GATE_FORMS,
               rates: Sequence[float] = WEAK_SWEEP) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Each form refit on Handler's two pinned ratios, its declared rows, and its off-target
    ratio at each rate, against candidate b through the same instrument and the same refit."""
    # `learning.candidate_rows` owns the row set, so a form is read on exactly the rows step 4
    # read the working rule on. Candidate b's three standing misses are the comparison.
    rows, table, base = [], [], None
    for name, gate in forms.items():
        try:
            got, measured = learning.candidate_rows(name, {**CANDIDATE_B, **gate})
        except ValueError as failed:  # the two pins are unreachable at any gains under this gate
            print(f"  {name}: {failed}")
            rows.append((f"{name}: the two-gain refit reaches Handler's pinned ratios", False))
            table.append({"form": name, "rule": "no refit"})
            continue
        held = np.array([bool(ok) for _, ok in got])
        rule = {**learning.STEP3, **CANDIDATE_B, **gate,
                **{k: measured[k] for k in ("eta_a", "eta_e")}}  # fmt: skip
        cued = np.log(acquisition(rule))
        weak = {hz: off_target(rule, hz) for hz in rates}
        if base is None:
            base = held
        else:
            rows.append((f"{name}: the two-gain refit reaches Handler's pinned ratios", True))
            rows.append((f"{name}: no row candidate b holds and it misses, "
                         f"{int(held.sum())} of {held.size} against {int(base.sum())}",
                         bool((held >= base).all())))  # fmt: skip
            rows.append((f"{name}: off-target ratio {abs(weak[WEAK_HZ] / cued):.4f} at "
                         f"{WEAK_HZ:g} Hz under {OFF_TARGET:g}",
                         abs(weak[WEAK_HZ] / cued) < OFF_TARGET))  # fmt: skip
        table.append({"form": name, "rule": measured["rule"], "eta_a": measured["eta_a"],
                      "eta_e": measured["eta_e"], "held": int(held.sum()), "cued_log": cued,
                      **{f"ratio_{hz:g}Hz": abs(weak[hz] / cued) for hz in rates},
                      "rest_31": measured["rest_31"], "moved_31": measured["moved_31"],
                      "s4_40_1": measured["s4_40_1"]})  # fmt: skip
    rows.append((VOLTAGE_SCOPE, learning.UNSUPPORTED))
    return rows, pd.DataFrame(table)


# Shen, Dasgupta and Navlakha 2023's associative learner, the sparse comparator.


class Fly:
    """Their second layer: `w[:, target] += beta phi`, the rest `*= 1 - alpha`, clipped."""

    # Their first layer holds no trainable parameters, so `w` is the whole persistent state.
    # The code here is the circuit's own, so the projection and the top-l are matched, not redrawn.

    def __init__(self, cells: int, outputs: int = 2, beta: float = 0.01,
                 alpha: float = 0.0) -> None:  # fmt: skip
        self.w = np.zeros((cells, outputs))
        self.beta, self.alpha = beta, alpha

    @property
    def state(self) -> int:
        return self.w.size

    def learn(self, phi: np.ndarray, target: int) -> None:
        self.w *= 1 - self.alpha
        self.w[:, target] += self.beta * phi
        np.clip(self.w, 0.0, 1.0, out=self.w)

    def read(self, phi: np.ndarray) -> np.ndarray:
        return phi @ self.w


def drivers(comp: plasticity.Compartments) -> int:
    """Pairs of KC row and compartment taking distinct updates: the independent adaptive state."""
    # Strengths taking identical updates from identical starts are not separate degrees of
    # freedom, so this count is the honest one (review after steps 3 and 4, finding 12).
    return len({(int(comp.kc_row[e]), int(col)) for e, col in np.argwhere(comp.share > 0)})


def budget(graph: connectome.Connectome, circ: conditioning.Circuit,
           fly: Fly) -> pd.DataFrame:  # fmt: skip
    """Both resource accounts, measured this run: the rule's state against the comparator's."""
    comp = learning.comps(graph, circ)
    rule = Rule.new(comp, 1)
    labelled = int(np.count_nonzero(comp.share))
    return pd.DataFrame([{"rule_states": rule.states, "rule_bytes": rule.nbytes,
                          "labelled": labelled, "drivers": drivers(comp),
                          "edges": int(comp.edges.size), "kc_rows": int(comp.kcs.size),
                          "compartments": len(plasticity.COMPARTMENTS),
                          "comparator_state": fly.state,
                          "comparator_bytes": int(fly.w.nbytes)}])  # fmt: skip


def comparator(circ: conditioning.Circuit) -> pd.DataFrame:
    """The same A, B and reversal on the same codes, at matched exposure and state budget."""
    rows = []
    kcs = np.unique(circ.plastic.pre.to_numpy())
    index = {int(cell): q for q, cell in enumerate(kcs)}
    for overlap in OVERLAPS:
        a, b = patterns(circ, overlap)
        phi = {}
        for name, cells in (("a", a), ("b", b)):
            v = np.zeros(kcs.size)
            v[[index[int(cell)] for cell in cells if int(cell) in index]] = 1.0
            phi[name] = v
        fly = Fly(kcs.size)
        fly.learn(phi["a"], 0)  # A appetitive
        fly.learn(phi["b"], 0)  # B appetitive
        before = {k: fly.read(v).copy() for k, v in phi.items()}
        fly.learn(phi["a"], 1)  # the reversal: A onto the opposite output
        moved = {k: float(fly.read(v)[1] - before[k][1]) for k, v in phi.items()}
        rows.append({
            "overlap": overlap, "cells_shared": int(np.isin(b, a).sum()),
            "cell_overlap": float(np.isin(b, a).mean()),
            "synapse_share": shared_share(circ, a, b),
            "a_change": moved["a"], "b_change": moved["b"],
            "b_over_a": moved["b"] / moved["a"] if moved["a"] else np.nan,
            "state": fly.state,
        })  # fmt: skip
    return pd.DataFrame(rows)


# The report's blocks.


def read_table(runner: Runner, cues: Sequence[Cue]) -> pd.DataFrame:
    """Per cue and stage, the post reads' MBON05 charge over that cue's pre reads."""
    df = runner.frame()
    out = []
    for cue in cues:
        table = learning.change(learning.by_pattern(df, cue.name))
        table.insert(0, "cue", cue.name)
        out.append(table)
    return pd.concat(out, ignore_index=True)


def group_mean(changes: pd.DataFrame, weight: dict[str, float], names: Sequence[str]) -> float:
    """The gamma-4 change over `names`, weighted by those groups' synapses onto the primary."""
    g4 = changes[changes.compartment == GAMMA4].set_index("group").change
    got = g4.reindex(list(names)).fillna(0.0).to_numpy()
    w = np.array([weight[name] for name in names])
    return float(np.average(got, weights=w)) if w.sum() else 0.0


def branch_rows(  # the circuit, the two patterns, the change table and its name
    circ: conditioning.Circuit, a: np.ndarray, b: np.ndarray, changes: pd.DataFrame, name: str,
) -> tuple[learning.Bounds, float, float]:  # fmt: skip
    """B's change under A's reversal against its shared synapse share times A's, the branch."""
    at = changes[changes.stage == "reverse_a"]
    weight = weights(circ, a, b)
    share = shared_share(circ, a, b)
    a_change = group_mean(at, weight, ["a_only", "shared"])
    b_change = group_mean(at, weight, ["shared", "b_only"])
    predicted = share * a_change
    ok = abs(b_change - predicted) <= max(BRANCH_TOL * abs(a_change), 1e-9)
    return ([(f"{name}: B's g4 change {b_change:+.5f} is its share {share:.4f} of A's "
              f"{a_change:+.5f}, predicted {predicted:+.5f}", ok)],
            b_change, predicted)  # fmt: skip


def locality_block(  # noqa: PLR0913 - the circuit, the background, the overlaps, the rule and its arm
    graph: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    weak_hz: float = 0.0, overlaps: Sequence[float] = OVERLAPS, rule: dict | None = None,
    arm: str = "absent", fraction: float = learning.FRACTION, name: str = "silent",
) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """A, B and A's reversal at each overlap, the strengths beside the charges."""
    print(f"\n== {name}: weak background {weak_hz:g} Hz, arm {arm}, cue fraction {fraction:g}")
    rows, tables = [], []
    for overlap in overlaps:
        a, b = patterns(circ, overlap, fraction)
        cues = [commanded("a", a, learning.RECORD), commanded("b", b, learning.RECORD)]
        block = f"{name} {overlap:.2f}"
        runner, changes = train(graph, circ, p, seeds, cues, rule=rule, weak_hz=weak_hz,
                                block=block)  # fmt: skip
        df = runner.frame()
        reads = read_table(runner, cues)
        for table in (changes, reads):
            table["overlap"], table["arm"], table["weak_hz"] = overlap, arm, weak_hz
        print(f"\noverlap {overlap:.3f}: {int(np.isin(b, a).sum())} of {b.size} cells shared, "
              f"synapse-weighted share {shared_share(circ, a, b):.4f}")  # fmt: skip
        learning.show(reads)
        print("the labelled gamma-4 strengths, per group:")
        learning.show(changes[changes.compartment == GAMMA4].drop(columns=["compartment"]))
        branch, got, want = branch_rows(circ, a, b, changes, block)
        rows += learning.frame_bounds(df, block) + branch
        if weak_hz == 0:
            untouched = changes[changes.group == "untouched"]
            rows.append((f"{block}: every untouched strength exactly one",
                         bool((untouched.w_after == 1.0).all())))  # fmt: skip
        tables.append(changes.assign(b_change=got, predicted=want))
    return rows, pd.concat(tables, ignore_index=True)


def gate_block(graph: connectome.Connectome, circ: conditioning.Circuit, p: Params,
               seeds: int) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Absent, constant and voltage-dependent, matched and native, under weak activity."""
    print(f"\n== gate: the three arms at overlap 1/3 under {WEAK_HZ:g} Hz weak activity")
    kept, rows, tables = parallel.RULE_ON_DEVICE, [], []
    try:
        for arm, gate in ARMS.items():
            for match in (False, True):
                rule, scale = arm_rule(arm, match=match)
                parallel.RULE_ON_DEVICE = False if gate else kept
                label = f"{arm} {'matched' if match else 'native'}"
                print(f"\n-- {label}: gain scale {scale:.9f}, rule {plasticity.rule_hash(rule)}")
                learning.identity(circ, p, rule, block=f"gate {label}", weak_hz=WEAK_HZ,
                                  gate={k: rule.get(k, 0.0) for k in plasticity.GATE})  # fmt: skip
                got, table = locality_block(graph, circ, p, seeds, WEAK_HZ, (1 / 3,), rule, arm,
                                            name=f"gate {label}")  # fmt: skip
                rows += got
                tables.append(table.assign(gate_arm=label, scale=scale))
    finally:
        parallel.RULE_ON_DEVICE = kept
    df = pd.concat(tables, ignore_index=True)
    print("\nthe gate's arms, the g4 change per group under A's reversal:")
    learning.show(df[(df.compartment == GAMMA4) & (df.stage == "reverse_a")]
                  .pivot_table(index="gate_arm", columns="group", values="change"), 5)  # fmt: skip
    # A scalar gate is absorbed by the gains it multiplies, so the matched constant arm is the
    # absent arm: the bound is the matching instrument's own test, not a receptor result.
    keyed = ["stage", "group", "compartment"]
    pair = {k: df[df.gate_arm == k].set_index(keyed).change for k in ARM_PAIR}
    gap = float((pair[ARM_PAIR[1]] - pair[ARM_PAIR[0]]).abs().max())
    rows += [
        (f"gate: the constant arm's matched scalar is 1 / (1 - gate_a) within {EXACT:g}",
         abs(arm_rule("constant", match=True)[1] * (1 - GATE_A) - 1.0) < EXACT),
        (f"gate: matched constant reproduces absent, change gap {gap:.3e} within {IDENTICAL:g}",
         gap <= IDENTICAL),
    ]  # fmt: skip
    return rows, df


def main(seeds: int = SEEDS, only: Sequence[str] | None = None) -> int:
    """Every block under the identity and the rule hash; nonzero on a miss or a failed block."""
    t0 = time.perf_counter()
    c = connectome.load()
    p = reflexes.PARAMS
    circ = conditioning.circuit(c)
    dense = conditioning.circuit(c, sub=circ.sub.silenced(circ.sub.select(["APL"])))
    rows: learning.Bounds = []
    tables: list[pd.DataFrame] = []

    def silent() -> learning.Bounds:
        return collect(locality_block(c, circ, p, seeds))

    def weak() -> learning.Bounds:
        got = collect(locality_block(c, circ, p, seeds, WEAK_HZ, name="weak"))
        for hz in WEAK_SWEEP:
            if hz != WEAK_HZ:
                got += collect(locality_block(c, circ, p, seeds, hz, (1 / 3,),
                                              name=f"weak {hz:g} Hz"))  # fmt: skip
        return got

    def collect(got: tuple[learning.Bounds, pd.DataFrame]) -> learning.Bounds:
        tables.append(got[1])
        return got[0]

    blocks = (("silent", silent), ("weak", weak),
              ("gate", lambda: collect(gate_block(c, circ, p, seeds))),
              ("dense", lambda: collect(locality_block(c, dense, p, seeds, WEAK_HZ, (1 / 3,),
                                                       fraction=DENSE, name="dense"))))  # fmt: skip
    for name, block in blocks:
        if only is not None and name not in only:
            continue
        learning.identity(circ, p, plasticity.RULE, block=name)
        started = time.perf_counter()
        try:
            rows += [(f"{name}: block ran", True), *block()]
        except Exception:  # noqa: BLE001 - one block's defect must not cost the others' rows
            traceback.print_exc(file=sys.stdout)
            rows.append((f"{name}: block ran", False))
        print(f"{name} block wall {time.perf_counter() - started:.0f}s")
        sys.stdout.flush()
    print("\n== comparator: Shen, Dasgupta and Navlakha 2023 on the same codes")
    learning.show(comparator(circ), 5)
    print("persistent adaptive state, both accounts, measured this run:")
    learning.show(budget(c, circ, Fly(int(np.unique(circ.plastic.pre.to_numpy()).size))))
    if tables:
        pd.concat(tables, ignore_index=True).to_parquet(
            "data/interference-changes.parquet", index=False
        )
    result = learning.verdict(rows)
    print(f"\n{time.perf_counter() - t0:.0f}s; exit {result}; {learning.tally(rows)}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--match", action="store_true", help="the matched-acquisition scalars, no card")
    ap.add_argument("--gate", action="store_true", help="the gate as a rule form, no card")
    ap.add_argument("--comparator", action="store_true", help="the sparse comparator, no card")
    ap.add_argument(
        "--voltage",
        action="store_true",
        help="the KC membrane under the commanded cue, the voltage gate's read",
    )
    ap.add_argument("--blocks", nargs="+", help="the blocks to run")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    args = ap.parse_args()
    if args.voltage:
        t0 = time.perf_counter()
        got = voltage_probe(conditioning.circuit(connectome.load()), reflexes.PARAMS)
        print(f"v - v_rest per probed KC under the commanded cue, {WEAK_HZ:g} Hz weak activity, "
              f"{VOLTAGE_MS:g} ms, wall {time.perf_counter() - t0:.1f}s")  # fmt: skip
        learning.show(got, 6)
        print(VOLTAGE_SCOPE)
        raise SystemExit(0)
    if args.match:
        base = acquisition(plasticity.RULE)
        print(f"the absent arm's one-KC acquisition {base:.9f}")
        for name in ARMS:
            armed, got = arm_rule(name, match=True)
            print(f"{name:9s} scale {got:.9f}, matched acquisition {acquisition(armed):.9f}, "
                  f"rule {plasticity.rule_hash(armed)}")  # fmt: skip
        raise SystemExit(0)
    if args.gate:
        t0 = time.perf_counter()
        checks, got = gate_forms()
        print(f"\n== the gate as a rule form, refit on Handler's two pinned ratios, "
              f"weak rate {WEAK_HZ:g} Hz, {WEAK_DRAWS} draws")  # fmt: skip
        learning.show(got, 4)
        code = learning.verdict(checks)
        print(f"\n{time.perf_counter() - t0:.0f}s; exit {code}; {learning.tally(checks)}")
        raise SystemExit(code)
    if args.comparator:
        learning.show(comparator(conditioning.circuit(connectome.load())), 5)
        raise SystemExit(0)
    raise SystemExit(main(args.seeds, args.blocks))
