"""Retention under tonic activity: the contrast benchmark, A then B, and the association stream."""

# Record research/learning/retention.md, plan docs/plans/2026-09-16-retention.md. Every number is
# a contrast between matched histories run as branches of one session, never a drift of the rest.

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the three benchmarks share the history instrument and the tonic run-in

from __future__ import annotations

import argparse
import sys
import time
import traceback
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly.core import connectome, lif
from learn2fly.learning import conditioning, interference, learning, plasticity
from learn2fly.learning.conditioning import FORWARD_MS, GAMMA4, ITI_MS, PRIMARY
from learn2fly.learning.interference import Cue, commanded
from learn2fly.learning.learning import RUN_IN_MS, TONIC
from learn2fly.validation import reflexes

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from learn2fly.core.lif import Params, Stimulus
    from learn2fly.learning.plasticity import Rule

SEEDS = learning.SEEDS
# The matched histories differ by one shot, `None` the unmodified arm. `learning.reversal_block`'s
# -1200 ms nets depression at RECORD's geometry; BACKWARD_MS clears the burst, so it potentiates.
BACKWARD_MS = -2000.0  # learning.IN_VIVO's backward interval; RECORD's train spans 1,725 ms
HISTORIES = (("depressed", FORWARD_MS), ("unmodified", None),
             ("reversal", interference.REVERSAL_MS), ("potentiated", BACKWARD_MS))  # fmt: skip
BASE = 1  # of HISTORIES: the unmodified arm every contrast is read against
EVENTS = ("background", "irrelevant", "retrieval", "new_learning")
INSTRUMENTS = ("isolated", "cumulative")
# The weak rate, sourced in research/learning/gate.md from Turner 2008 and Honegger 2011: 1 to 2
# spikes over 0.2 to 0.4 of trials in a 1 s cue; 2 and 5 Hz stay the sensitivity, as parameters.
WEAK_HZ, WEAK_BRACKET = 0.5, (0.2, 0.8)
WEAK_SWEEP = interference.WEAK_SWEEP
# Honegger 2011: about 11% of KCs are the weak population. Drawing the weak set at that
# fraction is the sourced condition; firing every unintended cell is an upper bound.
WEAK_FRACTION = 0.11
# Step 7's declared odour preparation (research/olfaction/dose-model.md): Inada's hold, the
# loading control, the model's `lif.V_GRADED` and Turner's dilution, 0.94% +/- 0.51% recruited.
ODOUR_DILUTION = "turner"
ODOUR_APL_MOHM = conditioning.APL_LOADED_MOHM
NEAR, FAR = 1 / 3, 0.0  # the new-learning cue's overlap with A, and the irrelevant cue's
INTERVALS = (ITI_MS, 600000.0)  # between A and B: one inter-trial interval and ten minutes
STREAM_N = 16  # associations; --stream-n declares another, the GPU budget's row
STREAM_SEED = 20260916  # the stream's independent cue draws from the pattern side
# tonic-writing.md's fitted 34 min read-tau, 1.38 to 1.87 over 24 reads at 25 s: the nearest
# measured per-read contraction, not this benchmark's fit; it prints beside `a` and bounds nothing.
READ_TAU_S = 34 * 60.0
FLOOR = 1e-9  # a contrast this small is not divided: the per-edge affine ratio is undefined
AFFINE_TOL = 1e-6  # the two histories' per-edge contraction, which the closed form calls equal
REST_MOVE = learning.READ_CV  # the unmodified arm's own move, the operating-point quantity


class Runner(interference.Runner):
    """interference.Runner whose background is TONIC, with weak activity off the cued cells."""

    def __init__(self, *args: object, **kw: object) -> None:
        super().__init__(*args, **kw)
        self.tonic = True  # every retention trial runs on the tonic background

    def background(self, comp: plasticity.Compartments, n: int, ms: float,
                   stims: Sequence[Stimulus] = ()) -> list[Stimulus]:  # fmt: skip
        """TONIC on every KC and DAN, `weak_hz` in place of TONIC's rate off the cued cells."""
        rates = np.zeros(n)
        rates[comp.kcs] = TONIC["kc_hz"]
        rates[comp.dans] = TONIC["dan_hz"]
        if self.weak_hz:
            rates[self.weak_cells] = self.weak_hz
        return [replace(s, driven=True) for s in lif.background(rates, stims, ms)] + list(stims)


def tonic_runner(  # noqa: PLR0913 - the graph, the circuit, the brains, the cues and the background
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    cues: Sequence[Cue], weak_hz: float, name: str,
    geometry: learning.Geometry = learning.RECORD, weak_fraction: float | None = None,
) -> Runner:  # fmt: skip
    """`learning.tonic_runner`'s run-in on this module's cues: the shared 120 s per block."""
    comp = learning.comps(c, circ)
    weak = np.setdiff1d(circ.kcs, np.concatenate([cue.cells for cue in cues]))
    if weak_fraction is not None:  # Honegger's weak population, the rest of the side silent
        size = min(round(weak_fraction * circ.kcs.size), weak.size)
        weak = np.sort(np.random.default_rng(STREAM_SEED).choice(weak, size, replace=False))
    runner = Runner(circ, p, seeds, learning.at_rest(comp, seeds), cues[0].cells, circ.dans,
                    geometry, name, cues=cues, weak_hz=weak_hz, weak_cells=weak)  # fmt: skip
    if any(
        s.censored
        for s in runner.brain.run(RUN_IN_MS, runner.background(comp, circ.sub.n, RUN_IN_MS))
    ):
        raise ValueError(f"{name} run-in censored")
    return runner


# Reading a contrast: the strengths off the rule, the response off a snapshot branch.


def cued(circ: conditioning.Circuit, cells: np.ndarray, output: str = PRIMARY) -> np.ndarray:
    """Bool per plastic edge: from one of `cells` onto `output`, the edges that read carries."""
    table = circ.plastic
    return np.isin(table.pre.to_numpy(), cells) & (table.post.to_numpy() == circ.outputs[output])


def shared_onto(circ: conditioning.Circuit, a: np.ndarray, b: np.ndarray,
                output: str = PRIMARY) -> float:  # fmt: skip
    """`interference.shared_share` on any output: of B's gamma-4 read, the share A also drives."""
    g4 = circ.plastic[GAMMA4].to_numpy()
    onto = cued(circ, b, output)
    total = g4[onto].sum()
    return float(g4[onto & np.isin(circ.plastic.pre.to_numpy(), a)].sum() / total) if total \
        else np.nan  # fmt: skip


def strengths(rule: Rule, edges: np.ndarray, branches: int) -> np.ndarray:
    """(branches, seeds, edges): the labelled gamma-4 strengths, branch major as the runs are."""
    w = rule.w[:, edges, plasticity.COMPARTMENTS.index(GAMMA4)]
    return w.reshape(branches, -1, w.shape[-1])


def weighted(w: np.ndarray, weight: np.ndarray) -> float:
    """One number from (seeds, edges): the synapse-weighted edge mean, averaged over seeds."""
    return float(np.average(w, axis=-1, weights=weight).mean())


def affine(now: np.ndarray, start: np.ndarray) -> tuple[float, float]:
    """The per-edge contraction `a` of the contrast, and how far the two histories' `a` differ."""
    # Under identical drives every update composes to `w' = a w + b`, so both contrasts contract
    # by one per-edge `a`; the two histories' disagreement is the closed form's residual, the test.
    ratios = []
    for h in range(len(HISTORIES)):
        if h == BASE:
            continue
        d0 = start[h] - start[BASE]
        keep = np.abs(d0) > FLOOR
        ratios.append(np.where(keep, (now[h] - now[BASE]) / np.where(keep, d0, 1.0), np.nan))
    gap = np.abs(np.array(ratios[1:]) - ratios[0])
    return float(np.nanmean(ratios[0])), float(np.nanmax(gap)) if gap.size else 0.0


def read_charge(runner: Runner, cue: Cue, event: str) -> np.ndarray:
    """One cue-only read on a snapshot branch: (branches, seeds) MBON05 charge in pC."""
    # A read is itself a write, so it never enters the trajectory it measures
    # (research/methods/evidence.md, "Diagnostic probes use separate snapshot branches").
    snapshot, first = runner.brain.snapshot(), len(runner.rows)
    runner.trial([name for name, _ in HISTORIES], "read", cells=cue.cells, pattern=cue.name,
                 event=event)  # fmt: skip
    runner.brain.restore(snapshot)
    got = pd.DataFrame(runner.rows[first:]).query("role == 'output' and output == @PRIMARY")
    return got.charge_pc.to_numpy().reshape(runner.branches, -1)


def contrast_rows(w: np.ndarray, charge: np.ndarray, weight: np.ndarray,
                  **key: object) -> list[dict]:  # fmt: skip
    """Each history's contrast against the unmodified arm, in strength, log strength and charge."""
    return [{**key, "history": name,
             "contrast_w": weighted(w[h] - w[BASE], weight),
             "contrast_log": weighted(np.log(w[h]) - np.log(w[BASE]), weight),
             "contrast_pc": float((charge[h] - charge[BASE]).mean()),
             "rest_w": weighted(w[BASE], weight), "rest_pc": float(charge[BASE].mean())}
            for h, (name, _) in enumerate(HISTORIES) if h != BASE]  # fmt: skip


def retention(table: pd.DataFrame) -> pd.DataFrame:
    """contrast(t) / contrast(t0) per history: the acquisition is the t0 row and never a ratio."""
    t0 = table[table.event == "t0"].set_index("history")
    out = table[table.event != "t0"].copy()
    for col in ("contrast_w", "contrast_log", "contrast_pc"):
        out["r_" + col.removeprefix("contrast_")] = (
            out[col].to_numpy() / t0[col].reindex(out.history).to_numpy()
        )
    return out


# The events a history is exposed to, each one inter-trial interval long.


def background_event(runner: Runner, cues: dict[str, Cue]) -> None:  # noqa: ARG001 - the event signature
    """One inter-trial interval of the tonic background alone: no cue, no shot."""
    comp, n = runner.brain.rule.comp, runner.circ.sub.n
    runner.brain.run(ITI_MS, [runner.background(comp, n, ITI_MS)] * runner.branches)


def irrelevant_event(runner: Runner, cues: dict[str, Cue]) -> None:
    runner.trial("event", "irrelevant", cells=cues["far"].cells, pattern="far")


def retrieval_event(runner: Runner, cues: dict[str, Cue]) -> None:
    runner.trial("event", "retrieval", cells=cues["a"].cells, pattern="a")


def new_learning_event(runner: Runner, cues: dict[str, Cue]) -> None:
    runner.trial("event", "pairing", FORWARD_MS, cells=cues["near"].cells, fine=True,
                 pattern="near")  # fmt: skip


EVENT: dict[str, Callable[[Runner, dict[str, Cue]], None]] = {
    "background": background_event, "irrelevant": irrelevant_event,
    "retrieval": retrieval_event, "new_learning": new_learning_event,
}  # fmt: skip


# Block 1: the contrast benchmark, the review's row.


def contrast_block(c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
                   weak_hz: float = WEAK_HZ, weak_fraction: float | None = None,
                   ) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """Matched histories and matched futures: the contrast after each event, on two instruments."""
    name = f"contrast {weak_hz:g} Hz" + (f" on {weak_fraction:.0%}" if weak_fraction else "")
    a, near = interference.patterns(circ, NEAR)
    _, far = interference.patterns(circ, FAR)
    cues = {"a": commanded("a", a, learning.RECORD),
            "near": commanded("near", near, learning.RECORD),
            "far": commanded("far", far, learning.RECORD)}  # fmt: skip
    print(f"\n== {name}: {len(HISTORIES)} matched histories on one {RUN_IN_MS / 1000:g} s "
          f"run-in, shots {[isi for _, isi in HISTORIES]}; the new-learning cue shares "
          f"{NEAR:.3f} of A's cells, the irrelevant one {FAR:.3f}")  # fmt: skip
    runner = tonic_runner(c, circ, p, seeds, list(cues.values()), weak_hz, name,
                          weak_fraction=weak_fraction)  # fmt: skip
    edges = cued(circ, a)
    weight = circ.plastic[GAMMA4].to_numpy()[edges]
    for _ in range(learning.PRE):
        runner.trial("pre", "pre", cells=a, pattern="a")
    runner.fork(len(HISTORIES))
    runner.trial([n for n, _ in HISTORIES], "pairing", [i for _, i in HISTORIES], cells=a,
                 fine=True, pattern="a", event="acquisition")  # fmt: skip
    runner.mark()
    start = strengths(runner.brain.rule, edges, runner.branches)
    rows = [{"instrument": "acquisition", "event": "t0", "affine_a": np.nan, "affine_gap": 0.0,
             **row} for row in contrast_rows(start, read_charge(runner, cues["a"], "t0"), weight,
                                             weak_hz=weak_hz)]  # fmt: skip
    for instrument in INSTRUMENTS:
        runner.brain.restore(runner.snapshot)
        for event in EVENTS:
            if instrument == "isolated":  # every probe from the one snapshot, never compounded
                runner.brain.restore(runner.snapshot)
            EVENT[event](runner, cues)
            w = strengths(runner.brain.rule, edges, runner.branches)
            a_hat, gap = affine(w, start)
            # The two instruments reach the same event on different session clocks, so their
            # rasters differ: the read's label carries both, and matching is read within one.
            charge = read_charge(runner, cues["a"], f"{instrument}/{event}")
            rows += [{"instrument": instrument, "event": event, "affine_a": a_hat,
                      "affine_gap": gap, **row}
                     for row in contrast_rows(w, charge, weight, weak_hz=weak_hz)]  # fmt: skip
    whole = pd.DataFrame(rows)
    acquired, table = whole[whole.event == "t0"], retention(whole)
    print("\nacquisition, the t0 contrast; no retention cell shares this table:")
    learning.show(acquired.drop(columns=["instrument", "event", "affine_a", "affine_gap"]), 5)
    print(f"\nretention, contrast(t)/contrast(t0), with the affine coefficient beside it and "
          f"{np.exp(-ITI_MS / 1000 / READ_TAU_S):.5f} per 25 s at the measured 34 min "
          "read-tau:")  # fmt: skip
    learning.show(table.drop(columns=["weak_hz", "rest_w", "rest_pc"]), 5)
    df = runner.frame()
    reads = df.query("phase == 'read' and role == 'output' and output == @PRIMARY")
    # Within one event and seed the four histories share a raster, so any spread in the delivered
    # cue rate is the circuit's feedback on the strengths they differ in; seeds are not compared.
    spread = float(reads.groupby(["event", "seed"]).kc_hz.apply(lambda g: g.max() - g.min()).max())
    rest = table.query("event == 'retrieval' and instrument == 'isolated'")
    moved = abs(float(rest.rest_w.iloc[0]) / float(acquired.rest_w.iloc[0]) - 1)
    contracted = 1 - float(rest.r_w.abs().max())
    print(f"\nthe operating point against the contrast, one retrieval from the snapshot: the "
          f"unmodified arm's cued g4 strength moves {moved:.5f}, its contrast contracts "
          f"{contracted:.5f}")  # fmt: skip
    keyed = acquired.set_index("history").contrast_w
    return learning.frame_bounds(df, name) + [
        (f"{name}: the forward shot's t0 contrast {keyed.depressed:+.5f} is negative and the "
         f"backward shot's {keyed.potentiated:+.5f} positive",
         bool(keyed.depressed < 0 < keyed.potentiated)),
        (f"{name}: matched future inputs, the histories' delivered cue rates spread "
         f"{spread:.3g} Hz", spread == 0.0),
        (f"{name}: both histories' contrasts contract by one per-edge factor, largest gap "
         f"{table.affine_gap.max():.3g} within {AFFINE_TOL:g}",
         bool(table.affine_gap.max() <= AFFINE_TOL)),
        (f"{name}: a retrieval moves the rest {moved:.5f}, under {REST_MOVE:g}, and contracts "
         f"the contrast {contracted:.5f}, further than the rest moved",
         bool(moved < REST_MOVE and contracted > moved)),
    ], table.assign(block="contrast")  # fmt: skip


# Block 2: A then B under TONIC, at three overlaps and two intervals.


def sequence_block(  # noqa: PLR0913 - the circuit, the brains, the overlap, the interval, the cues and the background
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int, overlap: float,
    interval_ms: float, weak_hz: float = WEAK_HZ, weak_fraction: float | None = None,
    cues: Sequence[Cue] | None = None, geometry: learning.Geometry = learning.RECORD,
    name: str | None = None,
) -> tuple[learning.Bounds, pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Learn A, wait, learn B, reverse A, each cue's contrast carried by its own counterfactual."""
    # `cues` given, the odour-driven entry: any two Cues run the same stages on the same reads.
    name = name or (f"A then B {overlap:.2f} at {interval_ms / 1000:g} s"
                    + (f" on {weak_fraction:.0%}" if weak_fraction else ""))  # fmt: skip
    if cues is None:
        cues = [commanded(label, cells, geometry) for label, cells
                in zip("ab", interference.patterns(circ, overlap), strict=True)]  # fmt: skip
    a, b = cues[0].cells, cues[1].cells
    share = interference.shared_share(circ, a, b)
    print(f"\n== {name}: {int(np.isin(b, a).sum())} of {b.size} cells shared, synapse-weighted "
          f"share {share:.4f}, weak activity {weak_hz:g} Hz")  # fmt: skip
    runner = tonic_runner(c, circ, p, seeds, cues, weak_hz, name, geometry, weak_fraction)
    print(f"weak cells {runner.weak_cells.size} of {circ.kcs.size} on the pattern side")
    edge = {cue.name: cued(circ, cue.cells) for cue in cues}
    weight = {k: circ.plastic[GAMMA4].to_numpy()[sel] for k, sel in edge.items()}
    for _ in range(learning.PRE):
        for cue in cues:
            runner.trial("pre", "pre", cells=cue.cells, pattern=cue.name)
    # Three branches: the whole sequence, and one counterfactual per cue that sees every trial
    # with that cue's own shots omitted. A cue's contrast is the full branch minus its own.
    arms = ("full", *(f"no_{cue.name}" for cue in cues))
    shot = {cue.name: k + 1 for k, cue in enumerate(cues)}
    runner.fork(len(arms))
    rows, changes = [], []

    def stage(label: str, cue: Cue, isi: float) -> None:
        before = runner.brain.rule.w.copy()
        runner.trial(list(arms), "pairing",
                     [isi, *(None if other is cue else isi for other in cues)],
                     cells=cue.cells, fine=True, pattern=cue.name, stage=label)  # fmt: skip
        rule = runner.brain.rule
        for g, arm in enumerate(arms):  # each branch's own groups: the starting state's share
            runs = slice(g * seeds, (g + 1) * seeds)
            changes.append(interference.written(replace(rule, w=rule.w[runs]), before[runs],
                                                circ, a, b, stage=label, branch=arm))  # fmt: skip
        for other in cues:
            w = strengths(rule, edge[other.name], len(arms))
            rows.append({"stage": label, "cue": other.name,
                         "contrast_w": weighted(w[0] - w[shot[other.name]], weight[other.name]),
                         "contrast_log": weighted(np.log(w[0]) - np.log(w[shot[other.name]]),
                                                  weight[other.name]),
                         "own_w": weighted(w[0], weight[other.name])})  # fmt: skip

    stage("learn_a", cues[0], FORWARD_MS)
    comp, n = runner.brain.rule.comp, circ.sub.n
    runner.brain.run(interval_ms, [runner.background(comp, n, interval_ms)] * runner.branches)
    stage("learn_b", cues[1], FORWARD_MS)
    stage("reverse_a", cues[0], interference.REVERSAL_MS)
    table = pd.DataFrame(rows).assign(overlap=overlap, interval_s=interval_ms / 1000,
                                      weak_hz=weak_hz)  # fmt: skip
    # A's retention is its contrast over its own acquisition; B's acquisition is B's own cell
    # at learn_b and never that one (research/methods/evidence.md, "Learning").
    taught = {cues[0].name: "learn_a", cues[1].name: "learn_b"}
    own = table[[taught[r.cue] == r.stage for r in table.itertuples()]]
    table["retained"] = (
        table.contrast_w.to_numpy() / own.set_index("cue").contrast_w.reindex(table.cue).to_numpy()
    )
    learning.show(table, 5)
    df = runner.frame()
    print(f"the outputs at every trial, MBON21 and MBON29 beside {PRIMARY}:")
    learning.show(df.query("role == 'output'").groupby(["output", "arm", "phase"])
                  [["charge_pc", "spikes", "roi"]].mean(), 4)  # fmt: skip
    marked = pd.concat(changes, ignore_index=True)
    g4 = marked[marked.compartment == GAMMA4].drop(columns=["compartment"])
    print("the labelled gamma-4 strengths per branch and group:")
    learning.show(g4, 5)
    full = marked[marked.branch == "full"].drop(columns=["branch"])
    branch, got, want = interference.branch_rows(circ, a, b, full, name)
    # Step 5's share law holds on silence, where a B-only cell keeps 1.0; under TONIC it writes,
    # so the surviving locality row is the branch where B was never learned (retention.md).
    off = off_target(g4, "learn_a")
    print(f"A's pairing: unintended over intended total gamma-4 change {off:.4g}, step 5's "
          "ratio under this background")  # fmt: skip
    at = g4[(g4.stage == "reverse_a") & (g4.branch == arms[2])].set_index("group").change
    local: learning.Bounds = []
    if {"shared", "a_only"} <= set(at.index):  # overlap 0 has no shared group, share 1 no a_only
        apart = float(abs(at["shared"] - at["a_only"]))
        print(f"with B never learned, A's reversal moves the shared group {at['shared']:+.5f} "
              f"and A's own {at['a_only']:+.5f}, apart by {apart:.5f}")  # fmt: skip
        local = [(f"{name}: with B never learned, A's reversal moves the shared and the A-only "
                  f"group apart by {apart:.5f}, within {interference.BRANCH_TOL:g} of B's "
                  f"{got:+.5f}", apart <= interference.BRANCH_TOL * abs(got) + 1e-9)]  # fmt: skip
    return learning.frame_bounds(df, name) + branch + local, table, marked.assign(
        overlap=overlap, interval_s=interval_ms / 1000, b_change=got, predicted=want,
        weak_fraction=weak_fraction or 1.0, off_target=off,
    )  # fmt: skip


def off_target(g4: pd.DataFrame, stage: str) -> float:
    """Step 5's ratio: each group's mean gamma-4 change times its synapses, unintended over cued."""
    at = g4[(g4.stage == stage) & (g4.branch == "full")].set_index("group")
    total = at.change * at.synapses
    intended = abs(total.reindex(["a_only", "shared"]).sum())
    return float(abs(total.get("untouched", 0.0)) / intended) if intended else np.nan


# Block 3: the association stream at fixed parameters and fixed persistent-state budget.


def stream_cues(circ: conditioning.Circuit, n: int,
                fraction: float = learning.FRACTION) -> list[Cue]:  # fmt: skip
    """`n` independent draws of the frozen cue size from the pattern side: overlap as it falls."""
    rng = np.random.default_rng(STREAM_SEED)
    size = round(fraction * circ.kcs.size)
    return [commanded(f"c{k}", np.sort(rng.choice(circ.kcs, size, replace=False)),
                      learning.RECORD) for k in range(n)]  # fmt: skip


def stream_block(  # noqa: PLR0913 - the graph, the circuit, the brains, the load and the background
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    n: int = STREAM_N, weak_hz: float = WEAK_HZ,
) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """N associations in sequence, each cue's contrast carried by its own counterfactual branch."""
    name = f"stream N={n}"
    cues = stream_cues(circ, n)
    pairs = [float(np.isin(x.cells, y.cells).mean())
             for i, x in enumerate(cues) for y in cues[i + 1 :]]  # fmt: skip
    print(f"\n== {name}: {cues[0].cells.size} cells per cue drawn independently from "
          f"{circ.kcs.size}, pairwise cell overlap {np.mean(pairs):.4f} +- {np.std(pairs):.4f}, "
          f"weak activity {weak_hz:g} Hz on the cues' complement")  # fmt: skip
    runner = tonic_runner(c, circ, p, seeds, cues, weak_hz, name)
    edge = {cue.name: cued(circ, cue.cells) for cue in cues}
    weight = {k: circ.plastic[GAMMA4].to_numpy()[sel] for k, sel in edge.items()}
    state = runner.brain.rule.states
    # Branch 0 runs the whole stream; branch k+1 runs it with cue k's shot omitted, so cue k's
    # contrast is branch 0 minus branch k+1 at any load and no read ever enters the stream.
    runner.fork(n + 1)
    rows = []
    for k, cue in enumerate(cues):
        runner.trial([cue.name, *[f"no_{q}" for q in range(n)]], "pairing",
                     [FORWARD_MS, *[None if q == k else FORWARD_MS for q in range(n)]],
                     cells=cue.cells, fine=True, pattern=cue.name, load=k + 1)  # fmt: skip
        for q in range(k + 1):
            w = strengths(runner.brain.rule, edge[cues[q].name], runner.branches)
            rows.append({"load": k + 1, "cue": q, "age": k - q,
                         "contrast_w": weighted(w[0] - w[q + 1], weight[cues[q].name]),
                         "contrast_log": weighted(np.log(w[0]) - np.log(w[q + 1]),
                                                  weight[cues[q].name]),
                         "own_w": weighted(w[0], weight[cues[q].name])})  # fmt: skip
    table = pd.DataFrame(rows)
    table["retained"] = (
        table.contrast_w.to_numpy()
        / table[table.age == 0].set_index("cue").contrast_w.reindex(table.cue).to_numpy()
    )
    print("acquisition against load, each cue's own contrast at the load it was learned:")
    learning.show(table[table.age == 0].drop(columns=["age", "retained"]), 5)
    print("retention against load, each earlier cue's contrast over its own acquisition:")
    learning.show(table.pivot_table(index="cue", columns="load", values="retained"), 4)
    fly = interference.Fly(int(np.unique(circ.plastic.pre.to_numpy()).size), outputs=1)
    print("the comparator on the same stream, Shen 2023, retention against load:")
    learning.show(stream_comparator(circ, cues, fly), 4)
    print("persistent adaptive state, both accounts, measured this run:")
    learning.show(interference.budget(c, circ, fly))
    first = table[table.cue == 0].set_index("load").retained
    return learning.frame_bounds(runner.frame(), name) + [
        (f"{name}: the persistent state is fixed across the stream, {state:,} rule states at "
         f"every load", runner.brain.rule.states == state),
        (f"{name}: cue 0 retains {first.iloc[-1]:.4f} of its acquisition at load {n}, at most "
         f"its {first.iloc[0]:.4f} at load 1", bool(first.iloc[-1] <= first.iloc[0])),
    ], table.assign(weak_hz=weak_hz, block="stream",
                    cue=[cues[k].name for k in table.cue])  # fmt: skip


def stream_comparator(circ: conditioning.Circuit, cues: Sequence[Cue],
                      fly: interference.Fly) -> pd.DataFrame:  # fmt: skip
    """Shen 2023 on the same stream: each cue's read over its read at the load it was learned."""
    kcs = np.unique(circ.plastic.pre.to_numpy())
    index = {int(cell): q for q, cell in enumerate(kcs)}
    phi = []
    for cue in cues:
        v = np.zeros(kcs.size)
        v[[index[int(cell)] for cell in cue.cells if int(cell) in index]] = 1.0
        phi.append(v)
    rows, own = [], {}
    for k, v in enumerate(phi):
        fly.learn(v, 0)
        for q in range(k + 1):
            got = float(fly.read(phi[q])[0])
            own.setdefault(q, got)
            rows.append({"load": k + 1, "cue": q, "retained": got / own[q]})
    return pd.DataFrame(rows).pivot_table(index="cue", columns="load", values="retained")


# Block 4: the odour-driven rows, in step 7's declared preparation.


def power(circ: conditioning.Circuit, cells: dict[str, np.ndarray],
          labels: tuple[str, str]) -> pd.DataFrame:  # fmt: skip
    """The power statement, per output: each cue's KCs, plastic edges and gamma-4 synapses."""
    # An odour cue reaches a compartment through the gamma-4 synapses its recruited cells carry,
    # and the pair separates on an output only where its shared share is under one.
    g4_col, rows = circ.plastic[GAMMA4].to_numpy(), []
    for output in conditioning.OUTPUTS:
        shared = shared_onto(circ, cells[labels[0]], cells[labels[1]], output)
        for label in labels:
            sel = cued(circ, cells[label], output)
            rows.append({"output": output, "cue": label, "kcs": int(cells[label].size),
                         "plastic_edges": int(sel.sum()), "g4_synapses": int(g4_col[sel].sum()),
                         "shared_share": shared})  # fmt: skip
    return pd.DataFrame(rows)


def odour_block(c: connectome.Connectome, sub: connectome.Connectome, p: Params, seeds: int,
                weak_hz: float = WEAK_HZ) -> tuple:  # fmt: skip
    """The dissimilar pair through `sequence_block`, in the dose model's declared preparation."""
    from learn2fly.mushroom_body import kenyon, representation

    # Step 7's declared odour parameter (research/olfaction/dose-model.md) at the model's
    # `lif.V_GRADED`: the swept 20 arm fails Fig 5D's pin (kc-reversal.md), so it is not declared.
    # The KC frame is `kenyon.FRAME`, step 12R's declared candidate (kc-frame.md).
    dilution = representation.protocol(ODOUR_DILUTION)
    with kenyon.preparation(), conditioning.apl_resistance(ODOUR_APL_MOHM):
        circ = conditioning.circuit(c, sub=sub)
        named = kenyon.glomeruli(c)
        labels = kenyon.DISSIMILAR  # the similar pair's measured gamma-4 share is 1.0000
        print(f"\n== odour: {labels}, dilution {ODOUR_DILUTION}, APL {ODOUR_APL_MOHM:g} MOhm, "
              f"V_GRADED {lif.V_GRADED:g}, Inada's hold at the per-family KC reversal, frame "
              f"{kenyon.FRAME}")  # fmt: skip
        got = representation.run_bank(circ.sub, p, labels, seeds, "independent", dilution)
        kc = np.concatenate(list(kenyon.kcs(circ.sub).values()))
        _, called = representation.turner_code(got, kc, labels, seeds,
                                               lif.baseline_ms(circ.sub, p))  # fmt: skip
        cells = {label: kc[called[label].to_numpy()] for label in labels}
        table = power(circ, cells, labels)
        learning.show(table, 4)
        rows = [(f"odour {output}: the dissimilar pair's gamma-4 share {shared:.4f} is under "
                 "one, so the pair separates on this output", bool(shared < 1.0))
                for output, shared in table.groupby("output", sort=False).shared_share.first()
                .items()]  # fmt: skip
        if table[table.output == PRIMARY].g4_synapses.min() == 0:
            return (  # nothing to write or read: the power statement is the row
                [*rows, (f"odour: each cue writes a gamma-4 synapse on {PRIMARY}", False)],
                table.assign(block="odour"),
            )
        cues = [representation.odour_cue(circ, named, label, cells[label], dilution)
                for label in labels]  # fmt: skip
        geometry = learning.Geometry(kenyon.ODOUR_MS, 20.0, learning.RECORD.pulses)
        got_rows, table, marked = sequence_block(
            c, circ, p, seeds, interference.shared_share(circ, cues[0].cells, cues[1].cells),
            ITI_MS, weak_hz, cues=cues, geometry=geometry, name="odour dissimilar",
        )  # fmt: skip
    return (
        rows + got_rows,
        table.assign(block="odour"),
        table.assign(block="odour"),
        marked.assign(block="odour"),
    )


def sequence_trends(table: pd.DataFrame) -> learning.Bounds:
    """A's retention after B and B's acquisition across the overlaps and the two intervals."""
    kept = table.query("cue == 'a' and stage == 'learn_b'").pivot_table(
        index="interval_s", columns="overlap", values="retained"
    )
    print("\nA's retention after B, by overlap and interval; its acquisition is a separate cell:")
    learning.show(kept, 5)
    gained = table.query("cue == 'b' and stage == 'learn_b'").pivot_table(
        index="interval_s", columns="overlap", values="contrast_w"
    )
    print("B's acquisition, its own contrast at learn_b:")
    learning.show(gained, 5)
    slow, fast = kept.index.max(), kept.index.min()
    return [
        (f"sequence: A retains {kept.loc[slow].mean():.4f} across the overlaps after the "
         f"{slow:g} s interval, at most its {kept.loc[fast].mean():.4f} after {fast:g} s",
         bool(kept.loc[slow].mean() <= kept.loc[fast].mean())),
        (f"sequence: B's acquisition {gained[gained.columns.max()].mean():+.5f} at overlap "
         f"{gained.columns.max():.3f} is smaller in magnitude than its "
         f"{gained[gained.columns.min()].mean():+.5f} at {gained.columns.min():.3f}, since the "
         "shared cells are already depressed",
         bool(abs(gained[gained.columns.max()].mean())
              < abs(gained[gained.columns.min()].mean()))),
    ]  # fmt: skip


# The report.


def main(seeds: int = SEEDS, only: Sequence[str] | None = None, n: int = STREAM_N, *,
         odour: bool = False) -> int:  # fmt: skip
    """Every block under the identity and the rule hash; nonzero on a miss or a failed block."""
    t0 = time.perf_counter()
    c = connectome.load()
    p = reflexes.PARAMS
    circ = conditioning.circuit(c)
    rows: learning.Bounds = []
    tables: list[pd.DataFrame] = []

    def collect(got: tuple) -> learning.Bounds:
        tables.extend(t for t in got[1:] if isinstance(t, pd.DataFrame))
        return got[0]

    def contrast() -> learning.Bounds:
        out = collect(contrast_block(c, circ, p, seeds, WEAK_HZ))
        for hz in WEAK_SWEEP:
            if hz != WEAK_HZ:
                out += collect(contrast_block(c, circ, p, seeds, hz))
        return out

    def sequence() -> learning.Bounds:
        out, got = [], []
        # The six overlap-by-interval rows fire every unintended cell, the upper bound; the
        # seventh draws the weak set at Honegger's fraction, the sourced condition.
        runs = [(overlap, interval, None) for interval in INTERVALS
                for overlap in interference.OVERLAPS]  # fmt: skip
        runs.append((1 / 3, INTERVALS[0], WEAK_FRACTION))
        for overlap, interval, fraction in runs:
            rows_, table, marked = sequence_block(c, circ, p, seeds, overlap, interval,
                                                  WEAK_HZ, fraction)  # fmt: skip
            out += rows_
            tables.extend((table, marked))
            if fraction is None:
                got.append(table)
        return out + sequence_trends(pd.concat(got, ignore_index=True))

    blocks = (("contrast", contrast), ("sequence", sequence),
              ("stream", lambda: collect(stream_block(c, circ, p, seeds, n))),
              ("odour", lambda: collect(odour_block(c, circ.sub, p, seeds))))  # fmt: skip
    for name, block in blocks:
        if only is not None and name not in only:
            continue
        if name == "odour" and not odour:
            print(f"\n== odour: --odour runs the dissimilar pair in step 7's declared "
                  f"preparation, dilution {ODOUR_DILUTION}, APL {ODOUR_APL_MOHM:g} MOhm, "
                  f"V_GRADED {lif.V_GRADED:g}, Inada's hold; its wall is the bank's")  # fmt: skip
            continue
        learning.identity(circ, p, plasticity.RULE, block=name, tonic=TONIC, weak_hz=WEAK_HZ)
        started = time.perf_counter()
        try:
            rows += [(f"{name}: block ran", True), *block()]
        except Exception:  # noqa: BLE001 - one block's defect must not cost the others' rows
            traceback.print_exc(file=sys.stdout)
            rows.append((f"{name}: block ran", False))
        print(f"{name} block wall {time.perf_counter() - started:.0f}s")
        sys.stdout.flush()
    if tables:  # a schema clash must cost the parquet and not the verdict the blocks earned
        try:
            pd.concat(tables, ignore_index=True).to_parquet(
                "data/retention-step7-strengths.parquet", index=False
            )
        except Exception:  # noqa: BLE001 - reported as its own failed bound
            traceback.print_exc(file=sys.stdout)
            rows.append(("the strengths parquet wrote", False))
    result = learning.verdict(rows)
    print(f"\n{time.perf_counter() - t0:.0f}s; exit {result}; {learning.tally(rows)}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", nargs="+", help="the blocks to run")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--stream-n", type=int, default=STREAM_N, help="associations in the stream")
    ap.add_argument("--odour", action="store_true", help="run the deferred odour-driven rows")
    args = ap.parse_args()
    raise SystemExit(main(args.seeds, args.blocks, args.stream_n, odour=args.odour))
