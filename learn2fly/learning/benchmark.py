"""Step 19A: the old/new/lure baseline, one schedule through the network and every comparator."""

# The record is research/learning/benchmark.md, the plan docs/plans/2026-09-18-benchmark.md.
# Step 14's teacher enters through `Arm.teacher` and `Arm.route` (teacher.py).

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the schedule, the network's run, the readout, the learners and the verdict

from __future__ import annotations

import argparse
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from learn2fly.core import connectome, lif, parallel, session
from learn2fly.learning import (
    bank,
    causal,
    conditioning,
    interference,
    learning,
    loop,
    plasticity,
    retention,
    teaching,
)
from learn2fly.learning.conditioning import FORWARD_MS, ITI_MS, WINDOW_MS
from learn2fly.learning.plasticity import Rule
from learn2fly.mushroom_body import kenyon, representation
from learn2fly.olfaction import operating
from learn2fly.validation import reflexes

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.lif import Params, Spikes, Stimulus

SEEDS = 12  # individuals per arm: they estimate uncertainty and never reset between tasks
CALIBRATION = 1000  # the readout cohort's first seed, naive individuals apart from every stream
# representation.BANK names. A and its similar lure are Chen's pair; B is the dissimilar odour.
A, LURE, B = "4O:1M", "1O:4M", "pentyl acetate"
COMPONENTS = ("3-octanol", "4-methylcyclohexanol")  # A's own components, never a load cue
LOAD_N, NOVEL_N = 16, 3
PROBE_BYTES = 256 << 20  # rule snapshots and trace buffers per probe batch, at least one cue
LOADS = (1, 2, 4, 8, 16)  # the probed loads: an engineering scale the bank bounds, not a capacity
EARLY = 4  # the load cues whose read at load EARLY the last load's read is set against
DRAW_SEED = 20260918  # orders the other 20 bank odours into load cues, novel lures and a context
DECADES = (-1.0, 1.0)  # the concentration probes around Turner's dilution, log10
JITTER = 0.3  # the variable arm's per-presentation log10 SD: an assumption, not a measurement
CONTEXT_DECADES = -1.0  # the context odour's dilution against Turner's
# Two commanded reinforcers on both hemispheres. Aso 2014b: MBON-g4>g1g2 is glutamatergic and
# drives avoidance, MBON-g1pedc>a/b GABAergic and drives attraction, so approach is -z05 + z11.
OUTCOMES = {"reward": ("PAM08", "PAM07"), "punishment": ("PPL101",)}
DAN_TYPES = tuple(teaching.GAMMA_DANS)  # the gamma lobe's six, read per trial by the runner
US = {"reward": 1, "punishment": -1}
READOUT = {"MBON05": -1.0, "MBON11": 1.0}
WRITES = {"MBON05": ("g4",), "MBON11": ("g1", "pedc")}  # where each type's outcome DANs write
MARGIN = 1.0  # a test is called where abs(d) exceeds one calibrated SD
OUTPUT_SPIKES = 1.0  # a working output: each type's naive mean evoked spikes per stream odour
REVERSALS, EXTINCTION = 4, 6  # B's reward episodes, A's cue-alone exposures
REST_MS = 600000.0  # between extinction and the recovery test
GEOMETRY = learning.Geometry(kenyon.ODOUR_MS, 20.0, learning.RECORD.pulses)
# The window a reward occupies after cue onset, the first pulse to the last burst's end: a
# trained cue alone is read there for what the reward's absence does to the DANs (step 14).
OMISSION = (FORWARD_MS, FORWARD_MS + GEOMETRY.pulses[-1] + GEOMETRY.burst_ms)
# 13A solved its level at the rule's silent start, and at the tonic rest it reads Hige's CS+ four
# times over, so the level block re-solves the same row at the rest. This is that solve.
LEVEL_GRID = (1.0, 2.0, 4.0)
REST_LEVEL = 2.002
LEVEL_TOL = 0.01  # the declared level against the block's own solve, relative
# The loop at the stream's operating point: the host at one block, the reference every arm is
# read against and the host fallback's length, the host at 2 and 10 ms, then the stream's own
# path, where an unset `RULE_ON_DEVICE` hands the rule to the kernel (teaching.LAUNCH_ARMS).
LAUNCH = ((f"{learning.FINE_MS:g} ms", learning.FINE_MS, False), ("2 ms", 2.0, False),
          ("10 ms", 10.0, False), ("stream path", learning.FINE_MS, None))  # fmt: skip
LAUNCH_MS: float | None = None  # the stream's launch length; None, the fine default the kernel takes whole
# The plan's declared bounds, fixed before the first headline run: a metric at least its floor,
# at most its ceiling. Acquisition, discrimination and the outcome read their intervals instead.
FLOORS = {"sparing": 0.8, "reversed": 0.5, "return": 0.5, "extinction": 0.2, "recovery": 0.25,
          "concentration": 0.5, "context": 0.5, "trial noise": 0.5, "load acquisition": 0.5,
          "load retention": 0.5}  # fmt: skip
CEILINGS = {"lure": 0.5, "novel lures": 0.5}
BOOT = 10000  # bootstrap draws over individuals, one seed
KEYS = ["cue", "phase", "label", "trial", "seed"]  # one read of one individual


# The stream.


class Step(NamedTuple):
    """One experience: a test, a pairing, the background alone, or snapshot probes."""

    kind: str  # "test", "pair", "rest" or "probe"
    cues: tuple[str, ...] = ()  # cue keys; a probe reads one per branch
    label: str = ""
    outcome: str | None = None
    condition: str = "tonic"  # a probe's background: tonic, silent or context


def keyed(name: str, decades: float = 0.0) -> str:
    """A cue key: the bank name at Turner's dilution, else the name and its offset in decades."""
    return name if not decades else f"{name} {decades:+g}"


def draw() -> tuple[list[str], list[str], str]:
    """The other bank odours in DRAW_SEED's order: the load cues, the novel lures, the context."""
    rest = sorted(set(representation.BANK) - {A, LURE, B, *COMPONENTS})
    order = [rest[k] for k in np.random.default_rng(DRAW_SEED).permutation(len(rest))]
    return order[:LOAD_N], order[LOAD_N : LOAD_N + NOVEL_N], order[LOAD_N + NOVEL_N]


def schedule(load: Sequence[str], novel: Sequence[str],
             sections: Sequence[str] = ("adversarial", "load")) -> list[Step]:  # fmt: skip
    """A, its lure, B with the other outcome, B reversed, A again, extinction, rest; the load."""
    steps: list[Step] = []
    if "adversarial" in sections:
        steps += [
            Step("test", (A,), "A naive"), Step("test", (LURE,), "lure naive"),
            Step("test", (B,), "B naive"), Step("pair", (A,), "A reward", "reward"),
            Step("test", (LURE,), "lure after A"), Step("test", (A,), "A acquired"),
            *variability((A, LURE), ""),
            Step("pair", (B,), "B punishment", "punishment"), Step("test", (B,), "B acquired"),
            Step("test", (A,), "A after B"), Step("test", (LURE,), "lure after B"),
            *variability((B,), "B "),
        ]  # fmt: skip
        for k in range(1, REVERSALS + 1):
            steps += [Step("pair", (B,), f"B reward {k}", "reward"),
                      Step("test", (B,), f"B reversal {k}")]  # fmt: skip
        steps += [Step("test", (A,), "A return"),
                  *(Step("test", (A,), f"A alone {k}") for k in range(1, EXTINCTION + 1)),
                  Step("test", (A,), "A extinguished"), Step("rest", label="rest"),
                  Step("test", (A,), "A recovered")]  # fmt: skip
    if "load" in sections:
        for k, cue in enumerate(load, 1):
            steps += [Step("pair", (cue,), f"load {k}", "reward"),
                      Step("test", (cue,), f"load {k} acquired")]  # fmt: skip
            if k in LOADS:
                steps.append(Step("probe", (*load[:k], A, B, LURE, *novel), f"load {k}"))
        steps += [Step("test", (cue,), "final") for cue in (A, B, *load, LURE, *novel)]
    return steps


def variability(names: Sequence[str], prefix: str) -> list[Step]:
    """Probes of learned cues: a decade either side of Turner's, the background off, a context."""
    # Each set reads where its association is expressed: A's and the lure's after A's
    # acquisition, B's after B's, since B's punishment reaches A's MBON11 input too.
    variants = tuple(keyed(x, d) for x in names for d in (DECADES[0], 0.0, DECADES[1]))
    return [Step("probe", variants, f"{prefix}concentration"),
            Step("probe", tuple(names), f"{prefix}silent", condition="silent"),
            Step("probe", tuple(names), f"{prefix}context", condition="context")]  # fmt: skip


def axes(steps: Sequence[Step], cue: str = A) -> pd.DataFrame:
    """Per test of `cue` after its first pairing: elapsed time, its reads before, later pairings."""
    rows, t, paired, reads, later = [], 0.0, None, 0, 0
    for step in steps:
        if step.kind == "pair" and paired is None and step.cues == (cue,):
            paired = t
        elif step.kind == "pair" and paired is not None:
            later += 1
        elif step.kind == "test" and paired is not None and step.cues == (cue,):
            rows.append({"label": step.label, "elapsed_s": (t - paired) / 1000, "reads": reads,
                         "pairings": later, "background": "tonic"})  # fmt: skip
            reads += 1
        if step.kind != "probe":  # a probe is a snapshot branch, off the individual's clock
            t += REST_MS if step.kind == "rest" else ITI_MS
    return pd.DataFrame(rows)


# The codes: every cue key's odour, dilution and Turner-called read set.


class Codes(NamedTuple):
    label: dict[str, str]
    dilution: dict[str, float]
    cells: dict[str, np.ndarray]  # the Turner-called KCs, the key a runner finds its cue by
    trials: dict[str, pd.Series]  # per KC, the trials of six it responded on


def codes(sub: connectome.Connectome, p: Params) -> Codes:
    """Turner's code for the bank at his dilution, and for A, the lure and B a decade off it."""
    turner = representation.protocol("turner")
    kc = np.concatenate(list(kenyon.kcs(sub).values()))
    base, n = lif.baseline_ms(sub, p), representation.SEEDS
    out = Codes({}, {}, {}, {})
    for labels, shift in ((tuple(representation.BANK), 0.0), ((A, LURE, B), DECADES[0]),
                          ((A, LURE, B), DECADES[1])):  # fmt: skip
        got = representation.run_bank(sub, p, labels, n, "independent", turner + shift)
        trials, called = representation.turner_code(got, kc, labels, n, base)
        for label in labels:
            key = keyed(label, shift)
            out.label[key], out.dilution[key] = label, turner + shift
            out.cells[key], out.trials[key] = kc[called[label].to_numpy()], trials[label]
    sets = [cells.tobytes() for cells in out.cells.values()]
    if len(set(sets)) < len(sets):
        msg = "two cue keys share a read set, and the runner finds a cue by its read set"
        raise ValueError(msg)
    return out


def shared(circ: conditioning.Circuit, a: np.ndarray, b: np.ndarray, output: str) -> float:
    """Of B's synapses where the type's outcome writes, the share from cells A also recruits."""
    # both of the type's cells, as the readout sums them; MBON11's compartments are g1 and pedc
    table = circ.plastic
    pre, post = table.pre.to_numpy(), table.post.to_numpy()
    onto = np.isin(post, [circ.outputs[output], circ.controls[output]]) & np.isin(pre, b)
    synapses = table[list(WRITES[output])].to_numpy().sum(1)
    total = synapses[onto].sum()
    return float(synapses[onto & np.isin(pre, a)].sum() / total) if total else np.nan


def written(circ: conditioning.Circuit, change: np.ndarray, cells: np.ndarray,
            output: str) -> np.ndarray:  # fmt: skip
    """Per replicate, the synapse-weighted mean of `change` (replicates, edges, compartments) on
    the edges from `cells` onto the type's two cells over its outcome's compartments, WRITES."""
    table = circ.plastic
    onto = np.isin(table.pre.to_numpy(), cells) & np.isin(
        table.post.to_numpy(), [circ.outputs[output], circ.controls[output]])  # fmt: skip
    col = [plasticity.COMPARTMENTS.index(x) for x in WRITES[output]]
    syn = table[list(WRITES[output])].to_numpy()[onto]
    return (change[:, onto][..., col] * syn).sum((1, 2)) / syn.sum()


def population(circ: conditioning.Circuit, code: Codes, keys: Sequence[str]) -> pd.DataFrame:
    """Per cue: the called KCs, their reliability, the weak responders the odour drives itself."""
    kcs = sum(v.size for v in kenyon.kcs(circ.sub).values())
    rows = []
    for key in keys:
        trials = code.trials[key]
        called = trials >= np.ceil(representation.SEEDS / 2)
        weak = (trials > 0) & ~called
        rows.append({"cue": key, "called": int(called.sum()), "called_share": called.sum() / kcs,
                     "called_reliability": float(trials[called].mean() / representation.SEEDS),
                     "weak": int(weak.sum()), "weak_share": weak.sum() / kcs,
                     "weak_reliability": float(trials[weak].mean() / representation.SEEDS)
                     if weak.any() else np.nan,
                     **{f"{t} share with A": shared(circ, code.cells[A], code.cells[key], t)
                        for t in READOUT}})  # fmt: skip
    return pd.DataFrame(rows)


# The network: individuals on one configuration, run over the schedule.


class Runner(retention.Runner):
    """retention.Runner under TONIC with no weak stream, a context odour's drive on demand, and
    the teacher: 19A's forced bursts, or step 14's light on the outcome's cells."""

    context: Stimulus | None = None
    launch_ms: float | None = None  # the stream's launch length; None is `trial`'s fine default
    per_cell: bool = False  # the DAN reads per cell beside the per-type rows

    @property
    def background_resolution(self) -> float | None:
        """Membrane-driven DAN feedback keeps learning online between presentations too."""
        return (self.launch_ms or learning.FINE_MS) if learning.BOUNDARY is not None else None

    def __init__(self, *args: object, teacher: dict[str, float] | None = None,
                 **kw: object) -> None:  # fmt: skip
        super().__init__(*args, **kw)
        # The light, nS on every cell of a DAN type over each pulse's burst; None keeps the
        # commanded bursts. The DAN reads cover DAN_TYPES, the outcome's cells among them.
        self.teacher = teacher
        types = self.circ.sub.neurons.type.to_numpy()
        self.dan_cells = {t: np.flatnonzero(types == t).astype(np.int32) for t in DAN_TYPES}
        cells = np.concatenate(list(self.dan_cells.values()))
        self.dan_index = np.full(self.circ.sub.n, -1, np.int64)
        self.dan_index[cells] = np.arange(cells.size)
        self.dan_rows: list[dict] = []

    def cue_stimuli(  # noqa: PLR0913 - the base signature, which this overrides
        self, cells: np.ndarray, dans: np.ndarray, geometry: learning.Geometry, cue_at: float,
        isi: float | None, p: Params, cue_ms: float | None = None,
    ) -> list[Stimulus]:  # fmt: skip
        """The cue, then the forced bursts, or under a teacher the light on each type's cells."""
        out = super().cue_stimuli(cells, dans, geometry, cue_at, isi, p, cue_ms)
        if isi is None or self.teacher is None:
            return out
        types = self.circ.sub.neurons.type.to_numpy()[dans]
        if missing := set(types) - set(self.teacher):
            msg = f"no light solved for {sorted(missing)}"
            raise ValueError(msg)
        onsets = cue_at + isi + np.array(geometry.pulses)
        return [*(s for s in out if not s.driven),
                *(lif.Stimulus(dans[types == t], 0.0, at, at + geometry.burst_ms,
                               conductance_ns=self.teacher[t])
                  for t in dict.fromkeys(types) for at in onsets)]  # fmt: skip

    def pulse_window(self) -> float:
        """Under the light a pulse's spikes are counted over the light's own extent."""
        return self.geometry.burst_ms if self.teacher is not None else super().pulse_window()

    def background(self, comp: plasticity.Compartments, n: int, ms: float,
                   stims: Sequence[Stimulus] = ()) -> list[Stimulus]:  # fmt: skip
        out = super().background(comp, n, ms, stims)
        return out if self.context is None else [*out, replace(self.context, t1_ms=ms)]

    def dan_reads(  # noqa: PLR0913 - the base signature, which this overrides
        self, record: Sequence[Spikes], run: int, cue: float, onsets: np.ndarray, window: float,
        **key: object,
    ) -> None:  # fmt: skip
        """Per DAN type, spikes per cell in the cue window, per pulse, in the reward's window
        and over the read; under `per_cell` each cell's row beside its type's, `cell` -1."""
        del run  # `key` carries the seed
        t = np.concatenate([s.t_ms for s in record])
        k = self.dan_index[np.concatenate([s.neuron for s in record])]
        t, k = t[k >= 0], k[k >= 0]
        windows = {"cue": (cue, cue + WINDOW_MS),
                   **{f"pulse{j + 1}": (at, at + window) for j, at in enumerate(onsets[:4])},
                   "omission": (cue + OMISSION[0], cue + OMISSION[1]),
                   "read": (cue, cue + OMISSION[1])}  # fmt: skip
        counts = {name: np.bincount(k[(t >= a) & (t < b)], minlength=self.dan_index.max() + 1)
                  for name, (a, b) in windows.items()}  # fmt: skip
        for name, cells in self.dan_cells.items():
            if not cells.size:
                continue
            at = self.dan_index[cells]
            per = {w: counts[w][at] if w in counts else np.full(cells.size, np.nan)
                   for w in ("cue", "pulse1", "pulse2", "pulse3", "pulse4", "omission", "read")}
            self.dan_rows.append({**key, "type": name, "cells": cells.size, "cell": -1,
                                  **{w: float(v.mean()) for w, v in per.items()}})  # fmt: skip
            if self.per_cell:
                self.dan_rows += [{**key, "type": name, "cells": 1, "cell": int(cell),
                                   **{w: float(v[j]) for w, v in per.items()}}
                                  for j, cell in enumerate(cells)]  # fmt: skip

    def dan_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.dan_rows)


class Arm(NamedTuple):
    name: str
    level: float | None  # the KC-to-MBON level; None is lif.ROUTES at the anatomy's APL weight
    rule: dict
    sections: tuple[str, ...]
    jitter: float = 0.0
    route: str = "inhibitory"  # MBON05's DAN edges, `loop.RECEPTORS`
    teacher: dict[str, float] | None = None  # the light, nS per DAN type; None, the forced burst


BOTH = ("adversarial", "load")
CANDIDATE = Arm("candidate", REST_LEVEL, plasticity.RULE, BOTH)


def arms() -> list[Arm]:
    """The candidate, then the retuned slow rule, the variable stream and the two level arms."""
    adversarial = ("adversarial",)
    return [CANDIDATE, Arm("slow rule", REST_LEVEL, bank.column_rule(bank.SLOW_MS), BOTH),
            Arm("variable", REST_LEVEL, plasticity.RULE, adversarial, JITTER),
            Arm("frozen level", None, plasticity.RULE, adversarial),
            Arm("13A level", loop.LEVEL, plasticity.RULE, adversarial)]  # fmt: skip


def configured(circ: conditioning.Circuit, arm: Arm) -> tuple[dict, conditioning.Circuit]:
    """The arm's route table and circuit: the APL-to-MBON weight at `loop.APL_AT` with a level,
    and MBON05's DAN edges on the arm's receptor route."""
    sub = circ.sub if arm.level is None else loop.apl_graph(circ.sub, loop.APL_AT)
    sub = loop.receptor_graph(sub, loop.RECEPTORS[arm.route])
    table = lif.ROUTES if arm.level is None else loop.level_table(arm.level)
    return table, circ if sub is circ.sub else circ._replace(sub=sub)


def start_of(rule: dict) -> float:
    """A rule's starting strength: the measured rest for `RULE`, a form's gamma4 rest on the
    one-KC instrument (`causal.rests`), else its closed-form rest."""
    if rule == plasticity.RULE:
        return learning.resting_measurement()["w_star"]
    if "form" in rule:
        return causal.rests(rule)["g4"]
    return bank.rest_of(rule, bank.scale())


def rule_at(comp: plasticity.Compartments, seeds: int, spec: dict, *, frozen: bool = False,
            twin: bool = False) -> Rule:  # fmt: skip
    """`spec` at its rest. `frozen` keeps that start with both gains zero; `twin` adds each
    individual's frozen twin as replicate `seeds` on, so both halves share every launch."""
    rule = Rule.new(comp, seeds * (1 + twin), "wt",
                    {**spec, "eta_a": 0.0, "eta_e": 0.0} if frozen else spec)  # fmt: skip
    own = {k: v for k, v in causal.rests(spec).items() if k != "g4"} if "form" in spec else {}
    bank.start_at(rule, own, start_of(spec))
    if learning.NORMALIZE_REST:
        rule.normalizer = start_of(spec)
        rule.w[:, comp.share > 0] = rule.normalizer
        rule.refresh()
    rule.live[seeds:] = False
    return rule


def cues(circ: conditioning.Circuit, named: set[str], code: Codes, jitter: float = 0.0,
         ) -> dict[str, interference.Cue]:  # fmt: skip
    """Every key as a Cue; under `jitter` each presentation draws its own dilution, seeded."""
    out = {}
    for k, key in enumerate(code.cells):
        label, at, rng = code.label[key], code.dilution[key], np.random.default_rng([DRAW_SEED, k])

        def build(t0: float, _p: Params, _ms: float | None, label: str = label, at: float = at,
                  rng: np.random.Generator = rng) -> list[Stimulus]:  # fmt: skip
            shift = rng.normal(0.0, jitter) if jitter else 0.0
            return [kenyon.odour_stimulus(circ.sub, named, label, t0, at + shift)]

        out[key] = interference.Cue(key, code.cells[key], build)
    return out


def individuals(  # noqa: PLR0913 - the circuit, the rules, the rule, the cues and the cohort
    circ: conditioning.Circuit, p: Params, rule: Rule, presented: dict[str, interference.Cue],
    seeds: int, first: int, name: str, teacher: dict[str, float] | None = None,
    kind: type[Runner] = Runner,
) -> Runner:  # fmt: skip
    """`seeds` individuals from seed `first` after the tonic run-in, every cue registered; a
    twinned rule (`rule_at`) runs each individual's frozen twin beside it as run `seeds` on.
    `kind` is the runner class, this module's or a subclass reading more of the head."""
    listed = list(presented.values())
    copies, spare = divmod(rule.w.shape[0], seeds)  # 2 with the twins, on their seeds' rasters
    if spare or copies not in (1, 2):
        msg = f"{name}: a rule of {rule.w.shape[0]} replicates for {seeds} individuals"
        raise ValueError(msg)
    runner = kind(circ, p, seeds * copies, rule, listed[0].cells, circ.dans, GEOMETRY, name,
                  cues=listed, weak_hz=0.0, weak_cells=np.empty(0, np.int64),
                  teacher=teacher)  # fmt: skip
    runner.launch_ms = LAUNCH_MS
    runner.brain = session.Session(circ.sub, p, list(range(first, first + seeds)) * copies, rule)
    ms = learning.RUN_IN_MS
    if any(s.censored for s in runner.brain.run(ms, runner.background(rule.comp, circ.sub.n, ms),
                                               launch_ms=runner.background_resolution)):
        msg = f"{name}: the tonic run-in censored"
        raise ValueError(msg)
    return runner


def run(runner: Runner, steps: Sequence[Step], code: Codes, dans: dict[str, np.ndarray],
        context: Stimulus) -> pd.DataFrame:  # fmt: skip
    """Every step on the runner's individuals; a probe reads one cue per branch of a fork."""
    comp, n = runner.brain.rule.comp, runner.circ.sub.n
    for step in steps:
        if step.kind == "rest":
            runner.brain.run(REST_MS, runner.background(comp, n, REST_MS),
                            launch_ms=runner.background_resolution)
        elif step.kind == "probe":  # a snapshot branch: the fork's writes never reach the stream
            main, trials = runner.brain, runner.trials
            head = runner.p.steps(learning.head_ms(runner.geometry, None, runner.geometry.cue_ms))
            # Fork and two read snapshots; device, download, converted and per-run traces.
            scratch = 3 * main.rule.fork_nbytes + 4 * 5 * 8 * main.runs * head * len(conditioning.probe(runner.circ))
            per = max(min(parallel.max_runs(runner.circ.sub) // main.runs,
                          PROBE_BYTES // scratch), 1)
            for at in range(0, len(step.cues), per):  # one probe trial, in forks a launch holds
                group = step.cues[at : at + per]
                runner.fork(len(group))
                runner.tonic = step.condition != "silent"
                runner.context = context if step.condition == "context" else None
                runner.trials = trials
                try:
                    runner.trial(list(group), "probe", cells=[code.cells[k] for k in group],
                                 stream=f"probe {step.label}", whole=False, label=step.label,
                                 outcome="none")  # fmt: skip
                finally:
                    runner.brain, runner.branches, runner.tonic, runner.context = main, 1, True, None
            runner.trials = trials + 1
        else:
            key, pair = step.cues[0], step.kind == "pair"
            if pair:
                runner.dans = dans[step.outcome]
            runner.trial(key, "pairing" if pair else "test", FORWARD_MS if pair else None,
                         cells=code.cells[key], fine=True, launch_ms=runner.launch_ms,
                         label=step.label, outcome=step.outcome or "none")  # fmt: skip
    return runner.frame()


# The fixed readout.


def responses(df: pd.DataFrame) -> pd.DataFrame:
    """Per read of one cue by one individual: each readout type's evoked spikes and charge."""
    # Both hemispheres' cells of a type sum, the output and its control, as a bilateral odour
    # drives both; the evoked count subtracts the pre-window, the tonic background's share.
    got = df[df.output.isin(list(READOUT))].rename(columns={"arm": "cue"}).pivot_table(
        index=KEYS, columns="output", values=["spikes_evoked", "charge_pc"], aggfunc="sum",
    )  # fmt: skip
    got.columns = [f"{'y' if v == 'spikes_evoked' else 'pc'} {t}" for v, t in got.columns]
    return got.reset_index()


class Readout(NamedTuple):
    """Each type's naive mean and SD, then the decision variable's centre and scale."""

    mean: dict[str, float]
    sd: dict[str, float]
    center: float = 0.0
    scale: float = 1.0

    def raw(self, y: pd.DataFrame, suffix: str = "") -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return sum(sign * (y[f"y {t}{suffix}"].to_numpy() - self.mean[t]) / self.sd[t]
                       for t, sign in READOUT.items())  # fmt: skip

    def d(self, y: pd.DataFrame, suffix: str = "") -> np.ndarray:
        """The approach variable in calibrated SDs: 0 is the naive cohort's mean."""
        return (self.raw(y, suffix) - self.center) / self.scale


def calibrate(y: pd.DataFrame) -> Readout:
    """From a naive cohort's reads alone: z per type, then d standardized on the same reads."""
    first = Readout({t: float(y[f"y {t}"].mean()) for t in READOUT},
                    {t: float(y[f"y {t}"].std()) for t in READOUT})  # fmt: skip
    raw = first.raw(y)
    return first._replace(center=float(np.mean(raw)), scale=float(np.std(raw, ddof=1)))


def learned(live: pd.DataFrame, twin: pd.DataFrame, readout: Readout) -> pd.DataFrame:
    """Per read: d of the individual and of its frozen twin, and Delta d, the learned index."""
    both = live.merge(twin, on=KEYS, suffixes=("", " twin"), validate="one_to_one")
    both["d"], both["d twin"] = readout.d(both), readout.d(both, " twin")
    both["value"] = both.d - both["d twin"]
    both["choice"], both["choice twin"] = stats.norm.cdf(both.d), stats.norm.cdf(both["d twin"])
    both["call"] = np.sign(both.d) * (np.abs(both.d) > MARGIN)
    return both


# The comparators on the same schedule: each has `trial`, `probe`, `rest` and `state`.


class Shen:
    """Shen 2023's learner, `interference.Fly`, output 0 reward and 1 punishment."""

    def __init__(self, cells: int) -> None:
        self.fly = interference.Fly(cells, outputs=2)

    @property
    def state(self) -> int:
        return self.fly.state

    def probe(self, phi: np.ndarray) -> float:
        read = self.fly.read(phi)
        return float(read[0] - read[1])

    def trial(self, phi: np.ndarray, us: int) -> float:
        got = self.probe(phi)
        if us:
            self.fly.learn(phi, 0 if us > 0 else 1)
        return got

    def rest(self, trials: int) -> None:
        del trials  # alpha 0: nothing decays between learning events


class Store:
    """Benna and Fusi's coupled store per outcome, `bank.Cascade`, one step per 25 s trial."""

    # A pairing depresses its outcome's store, as the rule does; every other read writes
    # `bank.READ_WRITE` of the cue back, the rule's measured cue-only write under TONIC.

    def __init__(self, cells: int, depth: int) -> None:
        self.stores = {us: bank.Cascade(cells, depth) for us in (1, -1)}

    @property
    def state(self) -> int:
        return sum(store.state for store in self.stores.values())

    def probe(self, phi: np.ndarray) -> float:
        return -self.stores[1].read(phi) + self.stores[-1].read(phi)

    def trial(self, phi: np.ndarray, us: int) -> float:
        got = self.probe(phi)
        for sign, store in self.stores.items():
            store.step(-phi if us == sign else bank.READ_WRITE * phi)
        return got

    def rest(self, trials: int) -> None:
        for store in self.stores.values():
            for _ in range(trials):
                store.step(np.zeros(store.u.shape[0]))


class Springer:
    """Springer and Nawrot 2021, their equations 1 to 9 and constants, one network per seed."""

    # eNeuro 8(3) ENEURO.0549-20.2021; eq 2's weight names, which eqs 5 and 8 need. M6 and MV2
    # read one set and take one update from one start, so one vector carries both.
    KCS, TOP, W1, W2, FAN = 2000, 100, 0.2, 0.01, (5, 15)
    R, RHO, DELTA = 0.3, 0.8, 0.0045

    def __init__(self, pns: int, seed: int) -> None:
        rng = np.random.default_rng([DRAW_SEED, seed])
        self.w1 = np.zeros((pns, self.KCS))
        for row in self.w1:  # each PN onto 5 to 15 KCs at 0.2
            row[rng.choice(self.KCS, rng.integers(self.FAN[0], self.FAN[1] + 1), replace=False)] = (
                self.W1
            )
        self.gain = rng.uniform(0.8, 1.0)  # the per-network factor on every PN pattern
        self.av = np.full(self.KCS, self.W2)  # onto M6 and MV2, which the PAM depresses
        self.app = np.full(self.KCS, self.W2)  # onto MVP2 and V2, which the PPL1 depresses

    @property
    def state(self) -> int:
        return 2 * self.KCS

    def kc(self, pn: np.ndarray) -> np.ndarray:
        """Eq 1, then the 100 most active KCs keep their rate and the rest are zero."""
        x = self.gain * pn @ self.w1
        out = np.zeros_like(x)
        top = np.argsort(x)[-self.TOP :]
        out[top] = x[top]
        return out

    def read(self, kc: np.ndarray) -> tuple[float, float, float, float]:
        """Eqs 2 to 4: MV2, MVP2, and M6 and V2 under their lateral inhibition."""
        mv2, mvp2 = float(kc @ self.av), float(kc @ self.app)
        m6 = mv2 - 0.6 / (1 + 200 * np.exp(-15 * mvp2))
        v2 = mvp2 - 0.6 / (1 + 200 * np.exp(-15 * mv2))
        return mv2, mvp2, m6, v2

    @staticmethod
    def preference(mv2: float, mvp2: float) -> float:
        """Eq 8, zero at the innate balance."""
        return (mvp2 - mv2) / (mvp2 + mv2) if mvp2 + mv2 else 0.0

    def probe(self, pn: np.ndarray) -> float:
        return self.preference(*self.read(self.kc(pn))[:2])

    def trial(self, pn: np.ndarray, us: int) -> float:
        """Eqs 5 to 7 at the trial's end; the preference is the trial's own read."""
        kc = self.kc(pn)
        mv2, mvp2, m6, v2 = self.read(kc)
        pam_in = m6 + self.R if us > 0 else self.RHO * m6 if us < 0 else m6
        ppl1_in = v2 + self.R if us < 0 else self.RHO * v2 if us > 0 else v2
        pam, ppl1 = (1 / (1 + 10000 * np.exp(-19 * x)) for x in (pam_in, ppl1_in))
        on = kc > 0
        self.av[on] = np.maximum(self.av[on] - pam * self.DELTA, 0.0)
        self.app[on] = np.maximum(self.app[on] - ppl1 * self.DELTA, 0.0)
        return self.preference(mv2, mvp2)

    def rest(self, trials: int) -> None:
        del trials  # the model has no dynamics between trials


Code = Callable[[str, str], "np.ndarray | None"]


def kc_code(circ: conditioning.Circuit, code: Codes) -> tuple[int, Code]:
    """The called KCs as a binary vector over the plastic KCs; no context or background input."""
    kcs = np.unique(circ.plastic.pre.to_numpy())

    def get(key: str, condition: str) -> np.ndarray | None:
        return np.isin(kcs, code.cells[key]).astype(float) if condition == "tonic" else None

    return kcs.size, get


def pn_code(named: set[str], code: Codes, context: str) -> tuple[int, Code]:
    """Olsen's PN rate per glomerulus over its ceiling; a context odour adds its own."""
    glomeruli = sorted(named)

    def rates(label: str, at: float) -> np.ndarray:
        hz = kenyon.pn_glomeruli(label, at).reindex(glomeruli).fillna(
            kenyon.PN_REST_HZ if kenyon.MISSING == "mask" else 0.0).to_numpy()
        return hz / kenyon.OLSEN[0]

    around = rates(context, representation.protocol("turner") + CONTEXT_DECADES)

    def get(key: str, condition: str) -> np.ndarray | None:
        if condition == "silent":
            return None
        x = rates(code.label[key], code.dilution[key])
        return np.minimum(x + around, 1.0) if condition == "context" else x

    return len(glomeruli), get


def replay(learner: Shen | Store | Springer, steps: Sequence[Step], code: Code,
           seed: int = 0) -> pd.DataFrame:  # fmt: skip
    """The schedule through a comparator: a trial reads and then writes, a probe only reads."""
    rows = []
    for step in steps:
        if step.kind == "rest":
            learner.rest(round(REST_MS / ITI_MS))
            continue
        for key in step.cues if step.kind == "probe" else step.cues[:1]:
            x = code(key, step.condition)
            if step.kind == "probe":
                value = np.nan if x is None else learner.probe(x)
            else:
                value = learner.trial(x, US.get(step.outcome, 0))
            rows.append({"cue": key, "phase": step.kind, "label": step.label, "seed": seed,
                         "value": value})  # fmt: skip
    return pd.DataFrame(rows)


# The metrics, one definition for every learner.


def at(wide: pd.DataFrame, label: str, cue: str) -> np.ndarray:
    return wide[(label, cue)].to_numpy() if (label, cue) in wide else np.full(len(wide), np.nan)


def mean(x: np.ndarray) -> float:
    """The mean over the individuals that have a value; nan where none has."""
    x = np.asarray(x, float)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else np.nan


def ratio(num: np.ndarray, den: np.ndarray) -> float:
    """A ratio of means over individuals; nan where the denominator's mean is zero or missing."""
    m = mean(den)
    return mean(num) / m if m and np.isfinite(m) else np.nan


def flipped(wide: pd.DataFrame) -> np.ndarray:
    """Per individual, the first reward episode after which B reads positive; inf where none."""
    got = np.column_stack([at(wide, f"B reversal {k}", B) for k in range(1, REVERSALS + 1)]) > 0
    return np.where(got.any(1), got.argmax(1) + 1.0, np.inf)


def reversed_share(wide: pd.DataFrame) -> float:
    """Of the individuals B's punishment turned negative, the share positive within REVERSALS."""
    learned = at(wide, "B acquired", B) < 0  # one that never learned it has nothing to reverse
    return float(np.mean(flipped(wide)[learned] <= REVERSALS)) if learned.any() else np.nan


def metrics(wide: pd.DataFrame, load: Sequence[str], novel: Sequence[str]) -> dict[str, float]:
    """Each quantity the benchmark reports apart, from individuals by (label, cue)."""
    acq, lure = at(wide, "A acquired", A), at(wide, "lure after A", LURE)
    back, gone = at(wide, "A return", A), at(wide, "A extinguished", A)
    probe, b_probe = at(wide, "concentration", A), at(wide, "B concentration", B)
    with np.errstate(invalid="ignore"):
        out = {
            "acquisition": mean(acq),
            "discrimination": mean(acq - lure),
            "outcome": mean(at(wide, "B acquired", B)),
            "lure": ratio(lure, acq),
            "outcome ratio": ratio(at(wide, "B acquired", B), acq),
            "sparing": ratio(at(wide, "A after B", A), acq),
            "reversed": reversed_share(wide),
            "return": ratio(back, acq),
            "extinction": ratio(back - gone, back),
            "recovery": ratio(at(wide, "A recovered", A) - gone, back - gone),
            "concentration": min(
                ratio(at(wide, "concentration", keyed(A, d)), probe) for d in DECADES
            ),
            "context": ratio(at(wide, "context", A), probe),
            "silent": ratio(at(wide, "silent", A), probe),
            "B concentration": min(
                ratio(at(wide, "B concentration", keyed(B, d)), b_probe) for d in DECADES
            ),
            "B context": ratio(at(wide, "B context", B), b_probe),
            "B silent": ratio(at(wide, "B silent", B), b_probe),
        }
        if load:
            # Means over cues, since one odour's drive of the readout is not another's: the later
            # half against the earlier, the first EARLY cues at the last load against load EARLY.
            got = np.array([at(wide, f"load {k} acquired", c) for k, c in enumerate(load, 1)])
            half, early, last = len(load) // 2, load[:EARLY], f"load {len(load)}"
            out |= {
                "load acquisition": ratio(got[half:].mean(0), got[:half].mean(0)),
                "load retention": ratio(np.mean([at(wide, last, c) for c in early], 0),
                                        np.mean([at(wide, f"load {EARLY}", c) for c in early], 0)),
                "novel lures": ratio(np.mean([at(wide, last, x) for x in novel], 0), got.mean(0)),
            }  # fmt: skip
    return out


def summary(table: pd.DataFrame, load: Sequence[str], novel: Sequence[str]) -> pd.DataFrame:
    """Every metric with its 95% percentile bootstrap over individuals."""
    wide = table.pivot_table(index="seed", columns=["label", "cue"], values="value", dropna=False)
    wide.columns = wide.columns.to_flat_index()
    point = metrics(wide, load, novel)
    rng = np.random.default_rng(DRAW_SEED)
    draws = [metrics(wide.iloc[rng.integers(0, len(wide), len(wide))], load, novel)
             for _ in range(BOOT if len(wide) > 1 else 0)]  # fmt: skip
    rows = []
    for name, value in point.items():
        got = np.array([d[name] for d in draws], float)
        got = got[np.isfinite(got)]
        lo, hi = np.percentile(got, [2.5, 97.5]) if got.size else (value, value)
        rows.append({"metric": name, "value": value, "lo": lo, "hi": hi, "n": len(wide)})
    return pd.DataFrame(rows)


def criteria(name: str, s: pd.DataFrame, sections: Sequence[str]) -> learning.Bounds:
    """The plan's declared bounds on one learner's summary."""
    v = s.set_index("metric")

    def shown(m: str) -> str:
        return f"{v.value[m]:+.3f} [{v.lo[m]:+.3f}, {v.hi[m]:+.3f}]"

    def floor(m: str, what: str) -> tuple[str, bool]:
        return (f"{name}: {what} {v.value[m]:.3f}, at least {FLOORS[m]:g}",
                bool(v.value[m] >= FLOORS[m]))  # fmt: skip

    def ceiling(m: str, what: str) -> tuple[str, bool]:
        return (f"{name}: {what} {v.value[m]:.3f}, at most {CEILINGS[m]:g}",
                bool(v.value[m] <= CEILINGS[m]))  # fmt: skip

    rows: learning.Bounds = []
    if "adversarial" in sections:
        rows += [
            (f"{name}: acquisition, A's Delta d {shown('acquisition')} after one episode, "
             "interval above 0", bool(v.lo["acquisition"] > 0)),
            (f"{name}: discrimination, A less the lure {shown('discrimination')}, interval "
             "above 0", bool(v.lo["discrimination"] > 0)),
            ceiling("lure", "the lure reads, of A,"),
            (f"{name}: different outcome, B's Delta d {shown('outcome')} after its punishment "
             "episode, interval below 0", bool(v.hi["outcome"] < 0)),
            floor("sparing", "sparing, A after B keeps"),
            floor("reversed", f"reversal, of those that learned B, positive by {REVERSALS}"),
            floor("return", "return, A after the reversal keeps"),
            floor("extinction", f"extinction, {EXTINCTION} cue-alone exposures lower A by"),
            # recovery is a share of the extinction loss, so it is scored where that loss exists
            (f"{name}: recovery, {REST_MS / 60000:g} min of rest restores {v.value['recovery']:.3f}"
             f" of the extinction loss, at least {FLOORS['recovery']:g}, where extinction holds",
             bool(v.value["extinction"] >= FLOORS["extinction"]
                  and v.value["recovery"] >= FLOORS["recovery"])),
            floor("concentration", "concentration, A a decade either side keeps"),
            floor("context", "context, reduced, A in a context odour keeps"),
            (f"{name}: Yang's context-dependent recovery", learning.UNSUPPORTED),
        ]  # fmt: skip
    if "load" in sections:
        rows += [floor("load acquisition", "load, the later half's acquisition over the earlier"),
                 floor("load retention", f"load, the first {EARLY} cues at {LOAD_N} keep"),
                 ceiling("novel lures", f"load, novel lures at {LOAD_N} read, of acquisition,"),
                 ]  # fmt: skip
    return rows


# The blocks.


def hige_at_rest(  # noqa: PLR0913 - the graph, the circuit, the rules, the brains, the glomeruli and the level
    c: connectome.Connectome, run_circ: conditioning.Circuit, p: Params, seeds: int,
    named: set[str], level: float, rule: dict = plasticity.RULE,
) -> pd.DataFrame:  # fmt: skip
    """MBON11 under Hige's two odours at `level`, clamped, on TONIC with `rule` at its rest."""
    comp = learning.comps(c, run_circ)
    cell, ms, n = run_circ.outputs[loop.HIGE_OUTPUT], conditioning.duration(), run_circ.sub.n
    rows = []
    start = learning.at_rest(comp, seeds) if rule == plasticity.RULE else         rule_at(comp, seeds, rule, frozen=False)  # fmt: skip
    with operating.routes(loop.level_table(level)), learning.no_threshold(loop.HIGE_OUTPUT):
        brain = session.Session(run_circ.sub, p, range(seeds), start)
        brain.run(learning.RUN_IN_MS, learning.tonic_stimuli(comp, n, learning.RUN_IN_MS))
        for cue in loop.HIGE_CUES:
            stims = learning.tonic_stimuli(comp, n, ms, loop.hige_cue(run_circ.sub, named, cue))
            for seed, s in enumerate(brain.run(ms, stims, probe=[cell], key=f"hige {cue}")):
                rows.append({"level": level, "cue": cue, "seed": seed, **loop.charges(s.g[0], p),
                             "censored": s.censored})  # fmt: skip
    return pd.DataFrame(rows)


def level_block(c: connectome.Connectome, circ: conditioning.Circuit, p: Params,
                seeds: int) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """13A's development row on TONIC at the rule's rest: the level, then Hige's other bars."""
    named, want = kenyon.glomeruli(c), loop.targets()
    hige = conditioning.circuit(c, sub=circ.sub, **learning.HIGE)
    run_circ = hige._replace(sub=loop.apl_graph(hige.sub, loop.APL_AT))
    column = {panel: f"{loop.PIPETTE[panel]} at {loop.HOLDS[0]:g}" for panel in ("3D", "4H")}
    print(f"\n== level: {loop.HIGE_OUTPUT} under Hige's odours on TONIC at the rest w* "
          f"{learning.resting_measurement()['w_star']:.4f}, APL weight {loop.APL_AT:g}, levels "
          f"{LEVEL_GRID}, {seeds} seeds")  # fmt: skip
    grid = pd.concat([hige_at_rest(c, run_circ, p, seeds, named, lv) for lv in LEVEL_GRID])
    panel, cue = loop.DEVELOPMENT
    target, sem = (float(x) for x in want.loc[loop.DEVELOPMENT, ["value", "sem"]])
    solved = loop.solve(grid[grid.cue == cue], target, column[panel])
    read = pd.concat([hige_at_rest(c, run_circ, p, seeds, named, lv)
                      for lv in (loop.LEVEL, REST_LEVEL)])  # fmt: skip
    runs = pd.concat([grid.assign(stage="grid"), read.assign(stage="read")], ignore_index=True)
    bars = []
    for level, got in read.groupby("level"):
        for (bar, which), row in want.loc[["3D", "4H"]].iterrows():
            model = float(got[got.cue == which][column[bar]].mean())
            bars.append({"level": level, "bar": f"{bar} {which}", "model_pc": model,
                         "hige_pc": row.value, "sem": row["sem"],
                         "holds": loop.held(model, row.value, row["sem"])})  # fmt: skip
    bars = pd.DataFrame(bars)
    print(f"the grid, {loop.HIGE_OUTPUT}'s charge in pC per pipette at {loop.HOLDS[0]:g} mV:")
    learning.show(grid.groupby(["cue", "level"])[list(column.values())].mean(), 1)
    print(f"the level solving Fig {panel}'s {cue} at the rest: {solved:.4f}; declared "
          f"{REST_LEVEL:g}; 13A's {loop.LEVEL:g} solved at the silent start")  # fmt: skip
    print("Hige's bars at 13A's level and at the declared one, both at the rest:")
    learning.show(bars, 2)
    own = f"{panel} {cue}"
    at_13a = float(bars[(bars.level == loop.LEVEL) & (bars.bar == own)].model_pc.iloc[0])
    rows: learning.Bounds = [
        ("level: no run censored", not bool(runs.censored.any())),
        (f"level: the declared {REST_LEVEL:g} within {LEVEL_TOL:.0%} of the solve {solved:.4f}",
         abs(REST_LEVEL / solved - 1) <= LEVEL_TOL),
        (f"level: 13A's level at the rest reads Fig {own} at {at_13a:.1f} pC against Hige's "
         f"{target:.1f}, outside {loop.HELD_SEM:g} SEM", not loop.held(at_13a, target, sem)),
    ]  # fmt: skip
    held_out = bars[(bars.level == REST_LEVEL) & (bars.bar != own)]
    rows += [(f"level {REST_LEVEL:g}: Hige's {r.bar} bar {r.hige_pc:.1f} +- {r.sem:.1f}, the "
              f"model {r.model_pc:.1f} pC", bool(r.holds))
             for r in held_out.itertuples()]  # fmt: skip
    return rows, runs


def launch_block(  # noqa: PLR0913 - the graph, the circuit, the rules, the brains, the codes, the glomeruli, the arm
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int, code: Codes,
    named: set[str], arm: Arm = CANDIDATE,
) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """The arm's first pairing and test of A at each LAUNCH arm from one state."""
    table, run_circ = configured(circ, arm)
    presented = {A: cues(run_circ, named, code)[A]}
    print(f"\n== launch, {arm.name}: A's pairing and test at {[a for a, _, _ in LAUNCH]} from one "
          f"state, level {arm.level:g}, {arm.route} route, TONIC, {seeds} individuals; the "
          f"teacher {'the forced burst' if arm.teacher is None else arm.teacher}")  # fmt: skip
    was, frames, logw = parallel.RULE_ON_DEVICE, [], {}
    try:
        with operating.routes(table):
            comp = learning.comps(c, run_circ)
            runner = individuals(run_circ, p, rule_at(comp, seeds, arm.rule, frozen=False),
                                 presented, seeds, 0, "launch", teacher=arm.teacher)  # fmt: skip
            runner.dans = run_circ.sub.select(list(OUTCOMES["reward"]))
            runner.mark()
            for name, ms, device in LAUNCH:
                parallel.RULE_ON_DEVICE = device
                runner.brain.restore(runner.snapshot)
                runner.trials, runner.rows = runner.pre_trials, []
                runner.trial(name, "pairing", FORWARD_MS, cells=code.cells[A], launch_ms=ms)
                runner.trial(name, "test", cells=code.cells[A], launch_ms=ms)
                frames.append(runner.frame())
                # Synapse-weighted (`written`): 7.4% of the cued edges carry no gamma-4 synapse
                # and sit at W_START, which an unweighted mean over the edges dilutes.
                logw[name] = float(written(
                    run_circ, np.log(np.maximum(runner.brain.rule.w, np.finfo(float).tiny)),
                    code.cells[A], conditioning.PRIMARY).mean())  # fmt: skip
    finally:
        parallel.RULE_ON_DEVICE = was
    df = pd.concat(frames, ignore_index=True)
    learning.show(df[df.output.isin(list(READOUT))].groupby(["arm", "phase", "output", "role"])[
        ["spikes_evoked", "charge_pc", "per_pulse"]].mean(), 4)  # fmt: skip
    ref = LAUNCH[0][0]
    rows = learning.frame_bounds(df, "launch")
    for name, _, _ in LAUNCH[1:]:
        gap = abs(logw[name] - logw[ref])
        print(f"launch {name}: A's cued gamma-4 mean log strength {logw[name]:.6f} against "
              f"{logw[ref]:.6f} at {ref}")  # fmt: skip
        rows.append((f"launch {name}: A's cued mean log strength within {teaching.CONVERGE:g} "
                     f"of {ref}, gap {gap:.3g}", gap <= teaching.CONVERGE))  # fmt: skip
    return rows, df


def delivered(df: pd.DataFrame, dans: dict[str, np.ndarray]) -> pd.DataFrame:
    """Each episode as the event list carried it: the outcome's cells, bursts and cue drive."""
    pairs = df.query("phase == 'pairing' and output == @conditioning.PRIMARY and role == 'output'")
    out = pairs.groupby(["label", "outcome"], sort=False).agg(
        cue=("arm", "first"), per_pulse=("per_pulse", "mean"), pulse1=("pulse1", "mean"),
        pulse4=("pulse4", "mean"), cue_kc_hz=("kc_hz", "mean"), individuals=("seed", "nunique"),
    ).reset_index()  # fmt: skip
    out["dan_cells"] = [dans[o].size for o in out.outcome]
    return out


def network(  # noqa: PLR0913 - the graph, the circuit, the rules, the brains, the arm and its inputs
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int, arm: Arm,
    code: Codes, named: set[str], readouts: dict,
) -> tuple[learning.Bounds, pd.DataFrame, pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """One arm: its readout's naive cohort where none is cached, then the live and twin stream;
    the rows, the reads, the cohort's reads and the DAN reads per trial."""
    load, novel, context = draw()
    table, run_circ = configured(circ, arm)
    comp = learning.comps(c, run_circ)
    dans = {k: run_circ.sub.select(list(v)) for k, v in OUTCOMES.items()}
    drive = kenyon.odour_stimulus(circ.sub, named, context, 0.0,
                                  representation.protocol("turner") + CONTEXT_DECADES)  # fmt: skip
    steps = schedule(load, novel, arm.sections)
    learning.identity(run_circ, p, arm.rule, block=f"stream {arm.name}", level=arm.level,
                      frame=kenyon.FRAME, start=start_of(arm.rule), jitter=arm.jitter,
                      sections=arm.sections, route=arm.route, teacher=arm.teacher,
                      tonic=learning.tonic_identity(), boundary=learning.BOUNDARY)  # fmt: skip
    rows: learning.Bounds = []
    with operating.routes(table):
        # The readout is the configuration's, calibrated on naive reads, which the teacher never
        # enters: a probe delivers no reinforcement, so the key is the level, the rule, the route.
        key = (arm.level, plasticity.rule_hash(arm.rule), arm.route)
        if key not in readouts:
            cohort = individuals(run_circ, p, rule_at(comp, seeds, arm.rule, frozen=False),
                                 cues(run_circ, named, code), seeds, CALIBRATION,
                                 f"{arm.name} readout")  # fmt: skip
            naive = responses(run(cohort, [Step("probe", tuple(representation.BANK), "naive")],
                                  code, dans, drive))  # fmt: skip
            readouts[key] = calibrate(naive), naive
            del cohort
        readout, naive = readouts[key]
        # The live individuals and their frozen twins in one session, so every launch carries
        # both halves (part B's A3); a twin's rows come back under its own seed.
        rule = rule_at(comp, seeds, arm.rule, twin=True)
        start = rule.w.copy()
        runner = individuals(run_circ, p, rule, cues(run_circ, named, code, arm.jitter), seeds,
                             0, arm.name, teacher=arm.teacher)  # fmt: skip
        frame = run(runner, steps, code, dans, drive)
        twins = frame.seed >= seeds
        dan_reads = runner.dan_frame().assign(learner=arm.name)
        dan_reads["twin"] = dan_reads.seed >= seeds
        dan_reads.loc[dan_reads.twin, "seed"] -= seeds
        got = {False: frame[~twins],
               True: frame[twins].assign(seed=frame.seed[twins] - seeds,
                                         block=f"{arm.name} twin")}  # fmt: skip
        for twin, name in ((False, arm.name), (True, f"{arm.name} twin")):
            rows += learning.frame_bounds(got[twin], name)
        rows.append((f"{arm.name} twin: the frozen twin's strengths never move",
                     bool(np.array_equal(runner.brain.rule.w[seeds:], start[seeds:]))))  # fmt: skip
    print(f"\nthe readout, {arm.name}: naive mean and SD of each type's evoked spikes over "
          f"{naive.cue.nunique()} odours and {seeds} individuals, {readout.mean} and "
          f"{readout.sd}; d's centre {readout.center:.3f}, scale {readout.scale:.3f}")  # fmt: skip
    stream_odours = {A, LURE, B, *load, *novel}
    innate = naive.assign(d=readout.d(naive)).groupby("cue")[
        [*(f"y {t}" for t in READOUT), "d"]].mean()  # fmt: skip
    print("each odour's naive reads, the innate bias the twin carries:")
    learning.show(innate, 2)
    quiet = innate.loc[sorted(stream_odours)][[f"y {t}" for t in READOUT]].min()
    rows += [(f"{arm.name}: output, every stream odour's naive {t} evoked spikes at least "
              f"{OUTPUT_SPIKES:g}, the least {quiet[f'y {t}']:.2f}",
              bool(quiet[f"y {t}"] >= OUTPUT_SPIKES)) for t in READOUT]  # fmt: skip
    print(f"the episodes as delivered, {arm.name}, live individuals; the punishment is B's one "
          "episode each, logged under the welfare policy:")  # fmt: skip
    learning.show(delivered(got[False], dans), 3)
    reads = learned(responses(got[False]), responses(got[True]), readout)
    order = list(dict.fromkeys(reads.sort_values("trial").label))
    cols = ["d", "d twin", "value", "choice", "call", *(f"y {t}" for t in READOUT),
            *(f"y {t} twin" for t in READOUT)]  # fmt: skip
    tests = reads[reads.phase == "test"].groupby(["label", "cue"], sort=False)[cols].mean()
    print(f"the tests in stream order, {arm.name}: d, the twin's d, Delta d (value), the choice "
          "probability, the call and each type's evoked spikes:")  # fmt: skip
    learning.show(tests.reindex(order, level=0), 3)
    named_tests = ["A naive", "A acquired", "lure after A", "B acquired", "A after B",
                   *(f"B reversal {k}" for k in range(1, REVERSALS + 1)), "A return",
                   "A extinguished", "A recovered"]  # fmt: skip
    wide = reads[reads.phase == "test"].pivot_table(index="seed", columns="label", values="value")
    print("every individual's Delta d at the named tests:")
    learning.show(wide.reindex(columns=[x for x in named_tests if x in wide]), 2)
    print("the four axes at each test of A, with its mean Delta d; the stream confounds them:")
    a_tests = reads[(reads.phase == "test") & (reads.cue == A)].groupby("label").value.mean()
    learning.show(axes(steps).assign(delta_d=lambda t: t.label.map(a_tests)), 3)
    probes = reads[reads.phase == "probe"].pivot_table(index="cue", columns="label",
                                                       values="value", sort=False)  # fmt: skip
    print("the snapshot probes, Delta d per cue, diagnostic and never retrievals:")
    learning.show(probes, 3)
    return rows, reads.assign(learner=arm.name), naive.assign(learner=arm.name), dan_reads


def comparators(c: connectome.Connectome, circ: conditioning.Circuit, code: Codes,
                named: set[str], seeds: int) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Shen, the coupled store at both sizings and Springer and Nawrot on the full schedule."""
    load, novel, context = draw()
    steps = schedule(load, novel)
    cells, kcs = kc_code(circ, code)
    pns, pn = pn_code(named, code, context)
    rule = Rule.new(learning.comps(c, circ), 1)
    drivers = interference.drivers(rule.comp)
    # Two stores, one chain per KC each: the allocated account splits the rule's states over
    # them, the independent one its drivers, the pairs of KC row and compartment written apart.
    depths = {"allocated": rule.states // (2 * cells),
              "independent": max(1, drivers // (2 * cells))}  # fmt: skip
    learners: dict[str, list] = {"Shen 2023": [(Shen(cells), kcs, 0)]}
    learners |= {f"coupled store, {k} ({d} deep)": [(Store(cells, d), kcs, 0)]
                 for k, d in depths.items()}  # fmt: skip
    learners["Springer and Nawrot 2021"] = [(Springer(pns, s), pn, s) for s in range(seeds)]
    frames, budget = [], [{"learner": "the rule", "allocated": rule.states, "independent": drivers,
                           "bytes": rule.nbytes}]  # fmt: skip
    for name, runs in learners.items():
        started = time.perf_counter()
        frames += [replay(learner, steps, get, seed).assign(learner=name)
                   for learner, get, seed in runs]  # fmt: skip
        state = runs[0][0].state
        budget.append({"learner": name, "allocated": state, "independent": state,
                       "bytes": 8 * state, "wall_s": time.perf_counter() - started})  # fmt: skip
    return pd.concat(frames, ignore_index=True), pd.DataFrame(budget)


def codes_block(circ: conditioning.Circuit, code: Codes) -> tuple[learning.Bounds, pd.DataFrame]:
    """Every stream cue's code: called KCs, reliability, weak responders, the share with A."""
    load, novel, _ = draw()
    keys = [*(keyed(x, d) for x in (A, LURE, B) for d in (DECADES[0], 0.0, DECADES[1])),
            *load, *novel]  # fmt: skip
    table = population(circ, code, keys)
    print("\n== codes at Turner's dilution and a decade either side: called KCs, reliability, the "
          "odour's own weak responders, and each readout type's share with A over both cells in "
          f"its outcome's compartments, {WRITES}:")  # fmt: skip
    learning.show(table, 3)
    return [(f"codes: {len(keys)} cue keys, each its own read set", True)], table


def stream_block(  # noqa: PLR0913 - the graph, the circuit, the rules, the brains, the codes, the glomeruli, the arms
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int, code: Codes,
    named: set[str], chosen: Sequence[str] | None,
) -> tuple[learning.Bounds, dict[str, pd.DataFrame]]:  # fmt: skip
    """Every chosen arm's stream against its twin, the comparators, the summary and the budgets."""
    load, novel, context = draw()
    print(f"\n== stream: A {A}, the lure {LURE}, B {B}; load cues {load}; novel lures {novel}; "
          f"context {context} at {CONTEXT_DECADES:+g} decade; {seeds} individuals")  # fmt: skip
    rows: learning.Bounds = []
    reads, naive, dans, summaries, walls, readouts = [], [], [], {}, {}, {}
    for arm in arms():
        if chosen is not None and arm.name not in chosen:
            continue
        started = time.perf_counter()
        got, table, cohort, dan_reads = network(c, circ, p, seeds, arm, code, named, readouts)
        walls[arm.name] = time.perf_counter() - started
        rows += got
        reads.append(table)
        naive.append(cohort)
        dans.append(dan_reads)
        summaries[arm.name] = summary(table, load if "load" in arm.sections else [], novel)
        rows += criteria(arm.name, summaries[arm.name], arm.sections)
        print(f"{arm.name}: wall {walls[arm.name]:.0f}s")
        sys.stdout.flush()
    if {"candidate", "variable"} <= set(summaries):
        noise = (summaries["variable"].set_index("metric").value["acquisition"]
                 / summaries["candidate"].set_index("metric").value["acquisition"])  # fmt: skip
        floor = FLOORS["trial noise"]
        rows.append((f"variable: trial noise, A's acquisition {noise:.3f} of the candidate's, at "
                     f"least {floor:g}", bool(noise >= floor)))  # fmt: skip
    others, budget = comparators(c, circ, code, named, seeds)
    for name, table in others.groupby("learner", sort=False):
        summaries[name] = summary(table, load, novel)
    rule = budget.iloc[0].drop("learner")  # every network arm carries the same rule state
    arms_rows = pd.DataFrame([{"learner": k, **rule, "wall_s": w} for k, w in walls.items()])
    budget = pd.concat([arms_rows, budget.iloc[1:]], ignore_index=True)
    table = pd.concat([s.assign(learner=k) for k, s in summaries.items()], ignore_index=True)
    print(
        "\nevery learner on one definition: the value, then its 95% interval over "
        "individuals; acquisition, discrimination and outcome in the learner's units"
    )
    learning.show(table.pivot_table(index="metric", columns="learner", values="value",
                                    sort=False), 3)  # fmt: skip
    learning.show(table.pivot_table(index="metric", columns="learner", values=["lo", "hi"],
                                    sort=False), 2)  # fmt: skip
    print("the three budgets: allocated state, independent adaptive state, bytes, and the wall:")
    learning.show(budget, 1)
    return rows, {"reads": pd.concat(reads, ignore_index=True),
                  "naive": pd.concat(naive, ignore_index=True), "summary": table,
                  "comparators": others, "budget": budget,
                  "dans": pd.concat(dans, ignore_index=True)}  # fmt: skip


def main(seeds: int = SEEDS, only: Sequence[str] | None = None,
         chosen: Sequence[str] | None = None) -> int:  # fmt: skip
    """Every block under the identity; nonzero on a miss or a failed block."""
    t0 = time.perf_counter()
    c = connectome.load()
    p = reflexes.PARAMS
    sub, _, _ = kenyon.mushroom_body(c)
    rows: learning.Bounds = []
    tables: dict[str, pd.DataFrame] = {}
    with loop.hige_preparation():
        circ = conditioning.circuit(c, outputs=tuple(READOUT), dans=OUTCOMES["reward"], sub=sub)
        named = kenyon.glomeruli(c)
        needs = {"codes", "launch", "stream"}
        code = codes(circ.sub, p) if only is None or needs & set(only) else None
        blocks = {"codes": lambda: codes_block(circ, code),
                  "level": lambda: level_block(c, circ, p, seeds),
                  "launch": lambda: launch_block(c, circ, p, seeds, code, named),
                  "stream": lambda: stream_block(c, circ, p, seeds, code, named, chosen),
                  }  # fmt: skip
        for name, block in blocks.items():
            if only is not None and name not in only:
                continue
            learning.identity(circ, p, plasticity.RULE, block=name, level=REST_LEVEL,
                              frame=kenyon.FRAME)  # fmt: skip
            started = time.perf_counter()
            try:
                got, table = block()
                rows += [(f"{name}: block ran", True), *got]
                tables |= table if isinstance(table, dict) else {name: table}
            except Exception:  # noqa: BLE001 - one block's defect must not cost the others' rows
                traceback.print_exc(file=sys.stdout)
                rows.append((f"{name}: block ran", False))
            print(f"{name} block wall {time.perf_counter() - started:.0f}s")
            sys.stdout.flush()
    for name, table in tables.items():  # a schema clash costs its own file and not the verdict
        try:
            table.to_parquet(f"data/benchmark-19a-{name}.parquet", index=False)
        except Exception:  # noqa: BLE001 - reported as its own failed bound
            traceback.print_exc(file=sys.stdout)
            rows.append((f"the {name} table wrote", False))
    result = learning.verdict(rows)
    print(f"\n{time.perf_counter() - t0:.0f}s; exit {result}; {learning.tally(rows)}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", nargs="+", choices=("codes", "level", "launch", "stream"))
    ap.add_argument("--arms", nargs="+", help="the stream's arms by name, every one by default")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    args = ap.parse_args()
    raise SystemExit(main(args.seeds, args.blocks, args.arms))
