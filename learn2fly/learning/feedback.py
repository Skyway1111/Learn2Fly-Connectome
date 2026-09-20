"""Step 14R: the teacher's and the observation's contracts on step 20's DANs."""

# The record is research/learning/feedback.md, the plan docs/plans/2026-09-20-feedback.md; the
# instrument is benchmark.py's runner on baseline.stage's result circuit, forked from one state.

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the probe, the forks, the four stages, the range and the rows share the
# step's one home

from __future__ import annotations

import argparse
import contextlib
import sys
import time
import traceback
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly.core import connectome, parallel
from learn2fly.learning import (
    baseline,
    benchmark,
    conditioning,
    learning,
    loop,
    plasticity,
    teacher,
    teaching,
)
from learn2fly.learning.benchmark import OUTCOMES, A, Arm
from learn2fly.learning.conditioning import CUE_AT_MS, FORWARD_MS, PRIMARY, PULSES, TAIL_MS
from learn2fly.mushroom_body import kenyon
from learn2fly.olfaction import operating

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from learn2fly.core.lif import Params, Spikes
    from learn2fly.learning.plasticity import Rule

SEEDS = learning.SEEDS
ARM = "offset-class"  # step 20's declared stream candidate, the bounded circuit's set point
# One snapshot, five graphs: MBON05's synapses onto the teacher DANs cut, MBON05 silenced, and
# those synapses at three and ten times their count, the gain the loop would need.
FORKS = ("intact", "cut", "blocked", "x3", "x10")
GAINS = {"x3": 3.0, "x10": 10.0}
READS = {"A alone": ("test", None, "none"), "A reward": ("pairing", FORWARD_MS, "reward")}
STATES = ("naive", "acquired")
RANGE = (0.9, 1.0, 1.1)  # the light's factors: the chain's slopes around the calibrated ns
# MBON05's admissible physiology as acute forks at the frozen operating point: the network's
# reversal at the anatomy rule's resistance, the pipette bracket, and Hafez's resistance.
PHYSIOLOGY = {"native": (None, "anatomy rule"), "E_I -109.35": (-109.35, "anatomy rule"),
              "E_I -47.74": (-47.74, "anatomy rule"), "E_I -150.7": (-150.7, "anatomy rule"),
              "Hafez 2023": (None, "Hafez 2023")}  # fmt: skip
CONTROL = ("inhibitory", "native")  # the configuration the host engine repeats
ENGINES = {"kernel": (None, None), "host": (False, benchmark.LAUNCH[0][1])}
CONDUCTANCES = ("ge", "gi", "gs", "gb")  # the probe's four, nS
FACTOR = 2.0  # the chain predicts the feedback's write move within this factor
ENGINE_TOL = 1e-6  # the host at one block against the kernel on a feedback move
SIGN = {"inhibitory": -1.0, "excitatory": 1.0}  # MBON05's synapse on the DAN, loop.RECEPTORS
CONTEXT = ("the bounded circuit at step 20's result stage; the whole brain does not preserve "
           "its baselines (operating-points.md)")  # fmt: skip
AXES = ["route", "physiology", "engine"]  # one configuration
KEYS = ["route", "physiology", "engine", "state", "fork", "label", "factor"]  # one read
STAGES = {"input": "MBON05's synaptic conductance on the DAN, nS ms per cell over the read",
          "spikes": "the reward's DANs' spikes per cell over the read",
          "dose g4": "the gamma-4 dose in pulse units on a cued KC row",
          "coin": "the coincidence integral on A's cued gamma-4 pairs, synapse-weighted",
          "write": "A's cued gamma-4 log strength onto MBON05"}  # fmt: skip
LOG = "data/feedback-14r"  # the tables' stem


class Probe(benchmark.Runner):
    """benchmark.Runner with the teacher DANs' membranes probed over the reward's window."""

    # The head covers that window for a test and a pairing alike, so two reads under one key
    # share their raster whatever their phase.

    def __init__(self, *args: object, **kw: object) -> None:
        super().__init__(*args, **kw)
        self.probed = np.concatenate([self.dan_cells[t] for t in teacher.TEACHERS])
        self.boundary = np.flatnonzero(self.circ.sub.neurons["class"].eq("boundary").to_numpy())
        self.inputs: list[dict] = []

    def probe(self) -> list[int]:
        return [*super().probe(), *self.probed.tolist()]

    def head(self, isi: float | None, cue_ms: float) -> float:
        return max(super().head(isi, cue_ms), CUE_AT_MS + benchmark.OMISSION[1] + TAIL_MS)

    def dan_reads(
        self, record: Sequence[Spikes], run: int, cue: float, onsets: np.ndarray, window: float,
        **key: object,
    ) -> None:  # fmt: skip
        """The base's spike counts, then each teacher type's conductance integral per window."""
        # nS ms per cell, the membrane input the light and MBON05's synapses compete on, with the
        # boundary cells' spike count, the raster's fingerprint.
        super().dan_reads(record, run, cue, onsets, window, **key)
        head = next(s for s in record if s.g is not None)  # the head is on the run's own clock
        origin, dt, base = cue - CUE_AT_MS, self.p.dt, len(conditioning.probe(self.circ))
        windows = {"cue": (cue, cue + conditioning.WINDOW_MS),
                   **{f"pulse{j + 1}": (at, at + window) for j, at in enumerate(onsets[:PULSES])},
                   "omission": (cue + benchmark.OMISSION[0], cue + benchmark.OMISSION[1]),
                   "read": (cue, cue + benchmark.OMISSION[1])}  # fmt: skip
        types = self.circ.sub.neurons.type.to_numpy()[self.probed]
        raster = int(sum(np.isin(s.neuron, self.boundary).sum() for s in record))
        for name, (a, b) in windows.items():
            i, j = round((a - origin) / dt), round((b - origin) / dt)
            if j > head.g.shape[-1]:
                msg = f"the {name} window ends past the probed head"
                raise ValueError(msg)
            g = head.g[base:, :, i:j].sum(-1) * dt
            for t in teacher.TEACHERS:
                if (types == t).any():
                    self.inputs.append({**key, "type": t, "window": name, "raster": raster,
                                        **dict(zip(CONDUCTANCES, g[types == t].mean(0),
                                                   strict=True))})  # fmt: skip

    def input_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.inputs)


# The forks.


def forks(circ: conditioning.Circuit) -> dict[str, connectome.Connectome]:
    """FORKS' graphs: intact, the pathway cut, MBON05 silenced, the pathway at each gain."""
    sub = circ.sub
    mbon, dans = sub.select([PRIMARY]), sub.select(list(teacher.TEACHERS))
    return {"intact": sub, "cut": sub.cut(mbon, dans), "blocked": sub.silenced(mbon),
            **{k: sub.scaled(mbon, dans, g) for k, g in GAINS.items()}}  # fmt: skip


@contextlib.contextmanager
def grafted(runner: benchmark.Runner, circ: conditioning.Circuit,
            graph: connectome.Connectome) -> Iterator[None]:  # fmt: skip
    """The runner on `graph` for the block."""
    # A restored state fits, since the graphs share `ptr` and `post` and every cell keeps its
    # reference intrinsic properties.
    kept = runner.circ, runner.brain.c
    runner.circ, runner.brain.c = circ._replace(sub=graph), graph
    try:
        yield
    finally:
        runner.circ, runner.brain.c = kept


@contextlib.contextmanager
def lit(runner: benchmark.Runner, factor: float) -> Iterator[None]:
    kept = runner.teacher
    runner.teacher = {t: v * factor for t, v in kept.items()}
    try:
        yield
    finally:
        runner.teacher = kept


def coincidence(rule: Rule, circ: conditioning.Circuit, cells: np.ndarray) -> np.ndarray:
    """Per replicate, the coincidence integral on A's cued gamma-4 pairs, synapse-weighted."""
    # Onto MBON05's two cells: the dopamine exposure the depression reads, weighted as the write.
    table = circ.plastic
    onto = np.isin(table.pre.to_numpy(), cells) & np.isin(
        table.post.to_numpy(), [circ.outputs[PRIMARY], circ.controls[PRIMARY]])  # fmt: skip
    col = plasticity.COMPARTMENTS.index(conditioning.GAMMA4)
    syn = table[conditioning.GAMMA4].to_numpy()[onto]
    return (rule.coin[:, rule.comp.kc_row[onto], col] * syn).sum(1) / syn.sum()


def configuration(  # noqa: PLR0913 - the graph, the circuit, the brains, the codes, the light and the arm's three axes
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    code: benchmark.Codes, named: set[str], level: float, ns: dict[str, dict[str, float]],
    route: str, physiology: str, engine: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """One configuration's reads: both states, every fork and the light range, from one run-in."""
    # Returns the DAN reads, the membrane inputs and the writes.
    e_i, resistance = PHYSIOLOGY[physiology]
    device, launch_ms = ENGINES[engine]
    keys = dict(zip(AXES, (route, physiology, engine), strict=True))
    arm = Arm(", ".join(keys.values()), level, plasticity.RULE, ("adversarial",), route=route,
              teacher=ns[route])  # fmt: skip
    table, run_circ = benchmark.configured(circ, arm)
    graphs = forks(run_circ)
    was = parallel.RULE_ON_DEVICE, benchmark.LAUNCH_MS
    parallel.RULE_ON_DEVICE, benchmark.LAUNCH_MS = device, launch_ms
    writes: list[dict] = []
    try:
        with (
            operating.routes(table),
            teaching.reversal(e_i),
            conditioning.resistance(("type", PRIMARY), teacher.RESISTANCES[resistance]),
        ):
            comp = learning.comps(c, run_circ)
            rule = benchmark.rule_at(comp, seeds, plasticity.RULE)
            runner = benchmark.individuals(run_circ, p, rule,
                                           benchmark.cues(run_circ, named, code), seeds, 0,
                                           "feedback", teacher=ns[route], kind=Probe)  # fmt: skip
            runner.per_cell = True
            runner.dans = run_circ.sub.select(list(OUTCOMES["reward"]))

            def read(state: str, fork: str, label: str, factor: float = 1.0) -> None:
                """One read from the marked state; the runner is left where the read ended."""
                runner.brain.restore(runner.snapshot)
                runner.trials = runner.pre_trials
                phase, isi, outcome = READS[label]
                tags = {**keys, "state": state, "fork": fork, "label": label, "factor": factor}
                with grafted(runner, run_circ, graphs[fork]), lit(runner, factor):
                    before = runner.brain.rule.w.copy()
                    coin0 = coincidence(runner.brain.rule, run_circ, code.cells[A])
                    n = len(runner.rows)
                    runner.trial(A, phase, isi, cells=code.cells[A], fine=True,
                                 launch_ms=runner.launch_ms, stream=f"feedback {label}",
                                 outcome=outcome, **tags)  # fmt: skip
                    cells = {t: runner.dan_cells[t].size for t in OUTCOMES["reward"]}
                    # the reward's types weighted by their cells
                    light = (sum(runner.teacher[t] * k for t, k in cells.items())
                             / sum(cells.values()))  # fmt: skip
                rule = runner.brain.rule
                change = np.log(np.maximum(rule.w, np.finfo(float).tiny) / before)
                frame = pd.DataFrame(runner.rows[n:])
                own = frame[(frame.output == PRIMARY) & (frame.role == "output")]
                dans = runner.dan_frame()
                dans = dans[(dans.label == label) & (dans.state == state) & (dans.fork == fork)
                            & (dans.factor == factor) & (dans.cell >= 0)]  # fmt: skip
                dose = teacher.doses(comp, dans.groupby("cell")["read"].sum() / seeds)
                writes.append({
                    **tags, "censored": bool(frame.censored.any()),
                    "bounded": bool(frame.bounded.all()),
                    **{f"{t} write": float(benchmark.written(run_circ, change, code.cells[A],
                                                              t).mean())
                       for t in benchmark.WRITES},
                    "coin": float((coincidence(rule, run_circ, code.cells[A]) - coin0).mean()),
                    "dose g4": dose[conditioning.GAMMA4],
                    "mbon05 spikes": float(own.spikes_evoked.mean()),
                    "mbon05 charge": float(own.charge_pc.mean()),
                    "kc_hz": float(own.kc_hz.mean()),
                    # the light's own conductance integral per cell over the pairing, nS ms
                    "light": light * runner.geometry.burst_ms * PULSES if isi is not None else 0.0,
                })  # fmt: skip

            for state in STATES:
                runner.mark()  # the acquired state is where the naive intact reward ended
                for fork in FORKS:
                    read(state, fork, "A alone")
                for factor in RANGE:
                    if factor != 1.0:
                        read(state, "intact", "A reward", factor)
                for fork in FORKS[1:]:
                    read(state, fork, "A reward")
                read(state, "intact", "A reward")
    finally:
        parallel.RULE_ON_DEVICE, benchmark.LAUNCH_MS = was
    return runner.dan_frame(), runner.input_frame(), pd.DataFrame(writes)


# The stages, one table, and what moves between forks and states.


def pooled(frame: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Per read, the reward's two DAN types as one population, each weighted by its cells."""
    weight = frame.cells if "cells" in frame else pd.Series(1.0, index=frame.index)
    total = weight.groupby([frame[k] for k in KEYS]).sum()
    return pd.DataFrame({c: (frame[c] * weight).groupby([frame[k] for k in KEYS]).sum() / total
                         for c in cols})  # fmt: skip


def stages(dans: pd.DataFrame, inputs: pd.DataFrame, writes: pd.DataFrame) -> pd.DataFrame:
    """Per read, the four stages over the reward's window on the reward's DANs."""
    # `input` is the total synaptic conductance per cell, exc and inh apart; MBON05's share is
    # the intact less the cut clone.
    per = dans[(dans.cell < 0) & dans.type.isin(OUTCOMES["reward"])].copy()
    per["pulse"] = per[[f"pulse{k + 1}" for k in range(PULSES)]].mean(axis=1)
    spikes = pooled(per, ["read", "omission", "cue", "pulse"]).add_prefix("spikes ")
    g = inputs[inputs.type.isin(OUTCOMES["reward"]) & (inputs.window == "read")]
    g = g.assign(exc=g["ge"] + g["gs"], inh=g["gi"] + g["gb"])  # `ge` is a DataFrame method
    cells = per.groupby([*KEYS, "type"]).cells.first().reset_index()
    g = g.merge(cells, on=[*KEYS, "type"])
    out = spikes.join(pooled(g, ["exc", "inh"]).add_prefix("input ")).join(writes.set_index(KEYS))
    return out.rename(columns={f"{PRIMARY} write": "write", "MBON11 write": "write g1pedc"})


def moves(table: pd.DataFrame) -> pd.DataFrame:
    """Intact less the cut and the blocked clone per read: the feedback's move, and the block's."""
    at = table.reset_index()
    at = at[at.factor == 1.0]
    cols = ["input inh", "input exc", "spikes read", "spikes omission", "spikes pulse", "dose g4",
            "coin", "write", "mbon05 spikes", "kc_hz"]  # fmt: skip
    wide = at.pivot_table(index=[*AXES, "state", "label"], columns="fork", values=cols)
    intact = wide.xs("intact", axis=1, level=1)
    diffs = [(intact - wide.xs(f, axis=1, level=1)).assign(against=f) for f in ("cut", "blocked")]
    return pd.concat(diffs).set_index("against", append=True).sort_index()


def gains(table: pd.DataFrame) -> pd.DataFrame:
    """Each GAINS clone less intact per read: the loop with the pathway at three and ten times."""
    at = table.reset_index()
    at = at[at.factor == 1.0]
    cols = ["input inh", "input exc", "spikes omission", "spikes pulse", "dose g4", "write"]
    wide = at.pivot_table(index=[*AXES, "state", "label"], columns="fork", values=cols)
    intact = wide.xs("intact", axis=1, level=1)
    diffs = [(wide.xs(f, axis=1, level=1) - intact).assign(gain=f) for f in GAINS]
    return pd.concat(diffs).set_index("gain", append=True).sort_index()


def by_type(dans: pd.DataFrame, inputs: pd.DataFrame) -> pd.DataFrame:
    """Per read and teacher type, intact less cut: MBON05's conductance and the type's spikes."""
    per = dans[(dans.cell < 0) & dans.type.isin(teacher.TEACHERS)].copy()
    per["pulse"] = per[[f"pulse{k + 1}" for k in range(PULSES)]].mean(axis=1)
    spikes = per.groupby([*KEYS, "type"])[["omission", "pulse"]].mean()
    g = inputs[inputs.window == "read"].groupby([*KEYS, "type"])[list(CONDUCTANCES)].mean()
    both = spikes.join(g.assign(exc=g["ge"] + g["gs"], inh=g["gi"] + g["gb"])[["exc", "inh"]])
    both = both.reset_index()
    both = both[both.factor == 1.0]
    wide = both.pivot_table(index=[*AXES, "state", "label", "type"], columns="fork",
                            values=["exc", "inh", "omission", "pulse"])  # fmt: skip
    return (wide.xs("intact", axis=1, level=1) - wide.xs("cut", axis=1, level=1)).sort_index()


def omission(table: pd.DataFrame) -> pd.DataFrame:
    """The trained cue alone less the naive cue on one raster, per fork: the omission signal."""
    # On the reward's DANs in the reward's window, with MBON05's own move.
    at = table.reset_index()
    at = at[(at.label == "A alone") & (at.factor == 1.0)]
    cols = ["spikes omission", "input inh", "input exc", "mbon05 spikes"]
    wide = at.pivot_table(index=[*AXES, "fork"], columns="state", values=cols)
    return (wide.xs("acquired", axis=1, level=1) - wide.xs("naive", axis=1, level=1)).sort_index()


def chain(table: pd.DataFrame) -> pd.DataFrame:
    """Per configuration and state, the light range's slopes and end points."""
    at = table.reset_index()
    at = at[(at.label == "A reward") & (at.fork == "intact")]
    rows = []
    for key, group in at.groupby([*AXES, "state"]):
        g = group.sort_values("factor")

        def slope(y: str, x: str, g: pd.DataFrame = g) -> float:
            return float(np.polyfit(g[x], g[y], 1)[0])

        rows.append({**dict(zip([*AXES, "state"], key, strict=True)),
                     "spikes per light": slope("spikes pulse", "light"),
                     "dose per spike": slope("dose g4", "spikes pulse"),
                     "coin per dose": slope("coin", "dose g4"),
                     "write per coin": slope("write", "coin"),
                     "write per dose": slope("write", "dose g4"),
                     "spikes low": float(g["spikes pulse"].iloc[0]),
                     "spikes high": float(g["spikes pulse"].iloc[-1]),
                     "write low": float(g.write.iloc[0]),
                     "write high": float(g.write.iloc[-1])})  # fmt: skip
    return pd.DataFrame(rows).set_index([*AXES, "state"])


def predicted(moved: pd.DataFrame, slopes: pd.DataFrame) -> pd.DataFrame:
    """The feedback's write move predicted from its dose move through the range's slope."""
    at = moved.xs(("A reward", "cut"), level=("label", "against"))
    rate = slopes["write per dose"].reindex(at.index)
    return pd.DataFrame({"dose move": at["dose g4"], "write per dose": rate,
                         "predicted": at["dose g4"] * rate, "measured": at.write,
                         "ratio": at.write / (at["dose g4"] * rate)})  # fmt: skip


def resolution(dans: pd.DataFrame, seeds: int) -> float:
    """One spike over the batch on the reward's DANs, in spikes per cell."""
    cells = dans[(dans.cell < 0) & dans.type.isin(OUTCOMES["reward"])].groupby("type").cells
    return 1.0 / (seeds * cells.first().sum())


# The rows.


def rows_of(  # noqa: PLR0913 - one configuration's seven tables
    key: tuple, table: pd.DataFrame, moved: pd.DataFrame, gone: pd.DataFrame, slopes: pd.DataFrame,
    guess: pd.DataFrame, inputs: pd.DataFrame, one: float,
) -> learning.Bounds:  # fmt: skip
    """The plan's rows on one configuration."""
    route, physiology, engine = key
    name, sign = ", ".join(key), SIGN[route]
    at = table.reset_index()
    own = at[(at.route == route) & (at.physiology == physiology) & (at.engine == engine)]
    naive = own[(own.state == "naive") & (own.fork == "intact") & (own.label == "A reward")
                & (own.factor == 1.0)]  # fmt: skip
    first = float(naive["spikes pulse"].iloc[0])
    m = moved.xs(key, level=AXES)
    feed, block = m.xs("cut", level="against"), m.xs("blocked", level="against")
    go = gone.xs(key, level=AXES)
    fingerprint = inputs[(inputs.route == route) & (inputs.physiology == physiology)
                         & (inputs.engine == engine)]  # fmt: skip
    same = fingerprint.groupby(["state", "label", "factor", "seed"]).raster.agg(["min", "max"])
    teach = {s: feed.loc[(s, "A reward"), "spikes pulse"] for s in STATES}
    dip = feed.loc[("naive", "A alone"), "spikes omission"]
    rows: learning.Bounds = [
        (f"{name}: the light's first pulse on the reward's DANs delivers {first:.3f} spikes per "
         f"cell, {teacher.TARGET} within {learning.DELIVERED}",
         abs(first - teacher.TARGET) <= learning.DELIVERED),
        (f"{name}: the forks share their raster, the boundary cells' counts identical across the "
         "clones of every read", bool((same["min"] == same["max"]).all())),
        (f"{name}: the omission signal, the trained cue alone against the naive cue in the "
         f"reward's window, {go.loc['intact', 'spikes omission']:+.4f} spikes per cell, has the "
         f"route's sign, {'negative' if sign > 0 else 'positive'}; one spike over the batch is "
         f"{one:.4g}", bool(-sign * go.loc["intact", "spikes omission"] > 0)),
        (f"{name}: the reward's teaching through feedback, intact less cut per pulse, "
         f"{teach['naive']:+.4f} naive and {teach['acquired']:+.4f} acquired, has the route's "
         "sign and shrinks across acquisition",
         bool(sign * teach["naive"] > 0 and abs(teach["acquired"]) < abs(teach["naive"]))),
        (f"{name}: step 14's block moves the acquired reward's write by "
         f"{block.loc[('acquired', 'A reward'), 'write']:+.5f} against the feedback's own "
         f"{feed.loc[('acquired', 'A reward'), 'write']:+.5f}, apart by more than the feedback's "
         "move: the block is not the feedback alone",
         bool(abs(block.loc[("acquired", "A reward"), "write"]
                  - feed.loc[("acquired", "A reward"), "write"])
              > abs(feed.loc[("acquired", "A reward"), "write"]))),
    ]  # fmt: skip
    if route == CONTROL[0]:
        rows.append((f"{name}: the teacher decreases through feedback: the naive omission read's "
                     f"reward DANs fire {dip:+.4f} spikes per cell intact less cut, below zero",
                     bool(dip < 0)))  # fmt: skip
    for state in STATES:
        s = slopes.loc[(*key, state)]
        rows.append((f"{name}, {state}: the light range: spikes rise from {s['spikes low']:.3f} "
                     f"to {s['spikes high']:.3f} per pulse and the write deepens from "
                     f"{s['write low']:+.5f} to {s['write high']:+.5f}",
                     bool(s["spikes high"] > s["spikes low"]
                          and s["write high"] < s["write low"])))  # fmt: skip
    guessed = guess.loc[(*key, "acquired")]
    if abs(guessed["dose move"]) > one * PULSES:
        rows.append((f"{name}: the feedback's acquired write move {guessed.measured:+.6f} against "
                     f"the chain's {guessed.predicted:+.6f}, ratio {guessed.ratio:.3f}, within a "
                     f"factor of {FACTOR:g}",
                     bool(1 / FACTOR <= guessed.ratio <= FACTOR)))  # fmt: skip
    else:
        rows.append((f"{name}: the feedback's dose move {guessed['dose move']:+.4g} pulse units "
                     "is under one spike over the batch, so the chain predicts nothing to test",
                     learning.UNSUPPORTED))  # fmt: skip
    return rows


def rows_across(table: pd.DataFrame, moved: pd.DataFrame, gone: pd.DataFrame) -> learning.Bounds:
    """The rows that read several configurations at once."""
    at = table.reset_index()
    rows: learning.Bounds = [
        ("forks: no read censored", not bool(at.censored.any())),
        ("forks: every strength finite in [0, W_MAX]", bool(at.bounded.all())),
    ]
    native = gone.xs(("native", "kernel"), level=("physiology", "engine"))
    signs = {r: float(np.sign(native.loc[(r, "intact"), "spikes omission"]))
             for r in loop.RECEPTORS if (r, "intact") in native.index}  # fmt: skip
    if len(signs) == len(loop.RECEPTORS):
        rows.append(("the routes' omission signals differ in sign, so the route's sign is the "
                     "conflicting measurement: Cohn 2015 Fig 3D's excitation of the gamma-4 DANs "
                     "against MaleCNS's glutamate call, loop-physiology.md's row; no constant "
                     f"moves. Signs {signs}",
                     signs["inhibitory"] * signs["excitatory"] < 0))  # fmt: skip
    if at.engine.nunique() == len(ENGINES):
        control = moved.xs(CONTROL, level=("route", "physiology")).xs("cut", level="against")
        for stage, label in (("spikes omission", "A alone"), ("write", "A reward")):
            got = control.xs(("acquired", label), level=("state", "label"))[stage]
            rows.append((f"engine: the feedback's acquired move on {stage}, "
                         + ", ".join(f"{e} {v:+.6f}" for e, v in got.items())
                         + f", the host at the block within {ENGINE_TOL:g} of the kernel",
                         bool(abs(got.max() - got.min()) <= ENGINE_TOL)))  # fmt: skip
    teach = moved.xs(("A reward", "cut"), level=("label", "against"))["spikes pulse"]
    for route in at.route.unique():
        own = teach.xs(route, level="route")
        rows.append((f"{route}: the feedback's sign on the reward's teaching is the route's in "
                     "every configuration and state: "
                     + ", ".join(f"{q}/{s} {v:+.4f}" for (q, _, s), v in own.items()),
                     bool((SIGN[route] * own > 0).all())))  # fmt: skip
    return rows


# The blocks.


@contextlib.contextmanager
def result_stage(c: connectome.Connectome, seeds: int) -> Iterator[tuple]:
    """Step 20's candidate: the graph, circuit, parameters, codes, glomeruli, level and light."""
    with baseline.stage(c, "result", ARM) as (full, sub, p):
        circ = conditioning.circuit(full, sub=sub, outputs=tuple(benchmark.READOUT),
                                    dans=teacher.TEACHERS)  # fmt: skip
        level = baseline.load_level(final=True)["level"]
        ns = baseline.load_light(baseline.DIRECTORY / "20-ns.json", level)["ns"]
        code = benchmark.codes(loop.apl_graph(sub, loop.APL_AT), p)
        learning.identity(circ, p, plasticity.RULE, block="feedback", level=level,
                          frame=kenyon.FRAME, context=CONTEXT, ns=ns, seeds=seeds,
                          boundary=learning.BOUNDARY, tonic=learning.tonic_identity())  # fmt: skip
        yield full, circ, p, code, kenyon.glomeruli(full), level, ns


def launch_block(c: connectome.Connectome, seeds: int) -> tuple[learning.Bounds, pd.DataFrame]:
    """The launch block under the light on both routes at step 20's level, one bound."""
    with (
        result_stage(c, seeds) as (full, circ, p, code, named, level, ns),
        baseline.teacher_at(level, baseline.DIRECTORY / "20-ns.json"),
    ):
        return teacher.launch_block(full, circ, p, seeds, code, named, ns)


def forks_block(c: connectome.Connectome, seeds: int, configurations: Sequence[tuple],
                ) -> tuple[learning.Bounds, dict[str, pd.DataFrame]]:  # fmt: skip
    """Every configuration's forks, states and range; the stage tables and the declared rows."""
    print(f"\n== forks: {[', '.join(k) for k in configurations]}: from one run-in, the reads "
          f"{list(READS)} in the forks {FORKS} from the naive and the acquired state on one "
          f"raster each, the light at {RANGE} of ns, {seeds} individuals; the teacher DANs' "
          "membranes probed")  # fmt: skip
    got: list[list[pd.DataFrame]] = [[], [], []]
    with result_stage(c, seeds) as (full, circ, p, code, named, level, ns):
        for key in configurations:
            started = time.perf_counter()
            tables = configuration(full, circ, p, seeds, code, named, level, ns, *key)
            for kept, table in zip(got, tables, strict=True):
                kept.append(table)
            print(f"{', '.join(key)}: wall {time.perf_counter() - started:.0f}s", flush=True)
    dans, inputs, writes = (pd.concat(k, ignore_index=True) for k in got)
    table = stages(dans, inputs, writes)
    moved, gone, slopes = moves(table), omission(table), chain(table)
    guess, one, gained = predicted(moved, slopes), resolution(dans, seeds), gains(table)
    pd.set_option("display.max_rows", 400)
    print(f"\nthe four stages per read over the reward's window, the reward's DANs pooled by "
          f"cell: {STAGES}")  # fmt: skip
    learning.show(table[["input exc", "input inh", "spikes read", "spikes omission",
                         "spikes pulse", "dose g4", "coin", "write", "write g1pedc",
                         "mbon05 spikes", "mbon05 charge", "kc_hz", "light"]], 4)  # fmt: skip
    print("\nintact less each fork per configuration, state and read: the feedback's move at "
          "every stage against the cut clone, step 14's block's against the blocked one:"
          )  # fmt: skip
    learning.show(moved, 5)
    print("\nintact less cut per teacher type: MBON05's synaptic conductance on each type over "
          "the read, nS ms per cell, and its spikes in the reward's window and per pulse:"
          )  # fmt: skip
    learning.show(by_type(dans, inputs), 4)
    print("\nthe omission signal: the trained cue alone less the naive cue on one raster, per "
          "fork, in the reward's window, with MBON05's own move:")  # fmt: skip
    learning.show(gone, 4)
    print(f"\nMBON05's synapses onto the teacher DANs at {GAINS}: each clone less intact per "
          "configuration, state and read:")  # fmt: skip
    learning.show(gained, 5)
    print("\nthe light range's slopes per configuration and state, and its end points:")
    learning.show(slopes, 5)
    print("\nthe feedback's write move on the reward predicted from its dose move through the "
          "range's slope, beside the measured move:")  # fmt: skip
    learning.show(guess, 6)
    print(f"\none spike over the batch on the reward's DANs is {one:.4g} spikes per cell")
    rows: learning.Bounds = []
    for key in configurations:
        rows += rows_of(key, table, moved, gone, slopes, guess, inputs, one)
    rows += rows_across(table, moved, gone)
    return rows, {"dans": dans, "inputs": inputs, "writes": writes,
                  "stages": table.reset_index(), "moves": moved.reset_index(),
                  "omission": gone.reset_index(), "chain": slopes.reset_index(),
                  "predicted": guess.reset_index(), "gains": gained.reset_index(),
                  "types": by_type(dans, inputs).reset_index()}  # fmt: skip


BLOCKS = ("launch", "forks", "engine")


def main(seeds: int = SEEDS, only: Sequence[str] | None = None) -> int:
    """Every block under the identity; nonzero on a miss or a failed block."""
    t0 = time.perf_counter()
    c = connectome.load()
    rows: learning.Bounds = []
    tables: dict[str, pd.DataFrame] = {}
    kernel = [(r, q, "kernel") for r in loop.RECEPTORS for q in PHYSIOLOGY]
    blocks = {"launch": lambda: launch_block(c, seeds),
              "forks": lambda: forks_block(c, seeds, kernel),
              "engine": lambda: forks_block(c, seeds, [(*CONTROL, e) for e in ENGINES]),
              }  # fmt: skip
    for name in BLOCKS if only is None else only:
        started = time.perf_counter()
        try:
            got, table = blocks[name]()
            rows += [(f"{name}: block ran", True), *got]
            tables |= ({f"{name}-{k}": v for k, v in table.items()} if isinstance(table, dict)
                       else {name: table})  # fmt: skip
        except Exception:  # noqa: BLE001 - one block's defect must not cost the others' rows
            traceback.print_exc(file=sys.stdout)
            rows.append((f"{name}: block ran", False))
        print(f"{name} block wall {time.perf_counter() - started:.0f}s")
        sys.stdout.flush()
    for name, table in tables.items():  # a schema clash costs its own file and not the verdict
        try:
            table.to_parquet(f"{LOG}-{name}.parquet", index=False)
        except Exception:  # noqa: BLE001 - reported as its own failed bound
            traceback.print_exc(file=sys.stdout)
            rows.append((f"the {name} table wrote", False))
    result = learning.verdict(rows)
    print(f"\n{time.perf_counter() - t0:.0f}s; exit {result}; {learning.tally(rows)}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", nargs="+", choices=BLOCKS, help="the blocks to run, in order")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    args = ap.parse_args()
    raise SystemExit(main(args.seeds, args.blocks))
