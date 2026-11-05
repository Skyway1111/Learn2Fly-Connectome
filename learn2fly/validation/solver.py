"""The constraint solver: a model of the fly brain against every measurement, each problem named.

A `Model` is a matched arm (`matched.spec`) with knobs. Each knob moves one per-cell field over a
selection of cells, bounded by its measurement and margin where one exists. A `Bench` holds one
arm open across candidates, so a candidate costs its per-cell table and its runs. `evaluate` reads
every constraint from one settled baseline per seed, forked into the gate's trials and every
held-out condition. The report names each problem:
- a row the model's mechanisms cannot reach, or one blocked at this operating point;
- a miss, with its value and interval;
- a row no knob moves, and a pair every knob trades;
- a knob a fit pins at its measurement's edge.

    python -m learn2fly.validation.solver --model explore --probe --fit 48
    python -m learn2fly.validation.solver --arm ref "ref@th=13@inh=6.5"
"""

# ruff: noqa: T201 - the report is printed

from __future__ import annotations

import argparse
import dataclasses
import re
import functools
import gc
import json
import time
import weakref
import numpy as np
import pandas as pd
import scipy.sparse as sp

from learn2fly import DATA
from learn2fly.core import connectome, lif, model_identity, parallel, session
from learn2fly.olfaction import operating
from learn2fly.validation import heldout, matched, reflexes
from learn2fly.vision import encoders

# ---- the model ----
SET = ("depression", "recovery", "static", "recovery2", "adaptation", "efficacy", "presynaptic")  # fields a knob sets, so even zero applies
FIELDS = {  # knob field -> (lif.rules column, how the value moves it)
    "threshold": ("v_th", "mV added"),
    "drive": ("v_rest", "mV added: a tonic depolarisation the leak relaxes to"),
    "resistance": ("r", "log10 factor"),
    "reversal": ("e_i", "mV added"),
    "inhibition": (None, "log10 factor on Params.inh_ratio, every inhibitory synapse"),
    "depression": ("release", "set: the share of its release resource a sender's spike spends"),
    "recovery": ("ad", "set, ms: the resource's recovery constant, stored as exp(-dt / tau)"),
    "adaptation": ("adapt", "set: R x dg each spike adds to the cell's own slow K+ conductance (gb, E_K,"
                            " the GABA-B family's decay), spike-frequency adaptation"),
    "efficacy": ("gain", "set: a factor on every event the cell transmits, its depletion unchanged"),
    "presynaptic": ("presyn", "set: the strength at which a terminal's gb divides its release; a terminal"
                              " already, as lif.PRESYNAPTIC names it"),
    "recovery2": ("ad2", "set, ms: a second resource spending as the first does, recovering at this"
                         " constant; edges with Connectome.edge_x -2 read it"),
    "size": ("r", "1 - alpha: R = R_X_N / (N^alpha ANCHOR_N^(1-alpha)) where R_IN records none"),
    "static": ("x0", "set: a sender's release resource fixed at this factor, never spent nor recovered,"
                     " depression's static-weakening control"),
}


@dataclasses.dataclass(frozen=True)
class Knob:
    """One dial: `field` moved by `value` over the cells `select` names."""

    name: str
    field: str
    select: tuple = ("all",)  # see `cells`
    value: float = 0.0
    bounds: tuple[float, float] = (-10.0, 10.0)
    measured: tuple[float, float] | None = None  # the measurement and its margin, in knob units
    source: str = "unsourced"

    def limits(self) -> tuple[float, float]:
        """The bounds, narrowed to the measurement's margin where one exists."""
        if self.measured is None:
            return self.bounds
        m, e = self.measured
        return max(self.bounds[0], m - e), min(self.bounds[1], m + e)


@dataclasses.dataclass(frozen=True)
class Model:
    """An arm of `matched.spec` and its knobs at their values."""

    name: str
    arm: str = "ref"
    knobs: tuple[Knob, ...] = ()

    @property
    def x(self) -> np.ndarray:
        return np.array([k.value for k in self.knobs])

    def at(self, x: np.ndarray) -> Model:
        """The same knobs at `x`, each clipped to its limits."""
        return dataclasses.replace(self, knobs=tuple(
            dataclasses.replace(k, value=float(np.clip(v, *k.limits())))
            for k, v in zip(self.knobs, x, strict=True)))  # fmt: skip


MN9_INHIBITORS = ("GNG095", "GNG088", "GNG017", "GNG473")  # matched-arms.md, the disinhibition rows
MODELS = {
    "reference": Model("reference"),
    "his": Model("his", "his"),
    "explore": Model("explore", "ref", (
        Knob("central threshold", "threshold", ("superclass", "cb_intrinsic"), 0.0, (-12.0, 5.0)),
        Knob("descending threshold", "threshold", ("superclass", "descending_neuron"), 0.0, (-12.0, 5.0)),
        Knob("optic threshold", "threshold", ("superclass", ("ol_intrinsic", "visual_projection")),
             0.0, (-5.0, 15.0)),
        Knob("MN9 inhibitors' drive", "drive", ("type", MN9_INHIBITORS), 0.0, (0.0, 25.0)),
        Knob("central drive", "drive", ("superclass", "cb_intrinsic"), 0.0, (0.0, 10.0)),
        Knob("inhibition", "inhibition", ("all",), 0.0, (-0.5, 1.0)),
    )),
}  # fmt: skip


SEZ_CHOLINERGIC = ("and", ("prefix", "type", ("GNG", "DNg", "DNge")), ("nt", "acetylcholine"))


def anatomy(bench: Bench) -> sp.csr_matrix:
    """`bench.signed()` with the arm's declared `@mn9out` efficacy undone, so knob groups read
    synapse counts rather than an intervention on them."""
    hit = re.search(r"@mn9out=([^@]+)", bench.arm)
    if hit is None:
        return bench.signed()
    g = bench.g
    fast = np.where(g.modulatory[g.pre], 0.0, lif.routed(g)[0].astype(float))
    fast = np.where(g.edge_x == -2, fast / float(hit.group(1)), fast)
    return sp.csr_matrix((fast, (g.pre, g.post)), shape=(g.n, g.n))


def feeding(bench: Bench) -> Model:
    """Mechanisms 1 and 2 as knobs at zero on the explore fit's optimum, so a search shows whether
    either earns its place. Mechanism 1 over the circuit around MN9, its groups read from the
    resolved weights rather than any label: tonic drive on MN9's excitatory and inhibitory
    premotor cells (20 or more synapses onto MN9), on the inhibitors of those excitatory cells
    (50 or more synapses onto them, Scapula's role) and on MN9, with the global inhibitory
    strength. Mechanism 2: depression on the cholinergic SEZ senders, at a recovery constant."""
    a, mn9 = anatomy(bench), bench.g.select(reflexes.MN9)
    onto = np.asarray(a[:, mn9].sum(1)).ravel()
    excite, inhibit = np.flatnonzero(onto >= 20), np.flatnonzero(onto <= -20)
    gate = np.flatnonzero(np.asarray(a[:, excite].sum(1)).ravel() <= -50)
    ids = lambda cells: ("bodyId", tuple(str(i) for i in bench.g.neurons.bodyId.iloc[cells]))  # noqa: E731
    return Model("feeding", "ref", (
        Knob("descending threshold", "threshold", ("superclass", "descending_neuron"), 4.25, (-5.0, 12.0)),
        Knob("central drive", "drive", ("superclass", "cb_intrinsic"), 6.25, (0.0, 10.0)),
        Knob("inhibition", "inhibition", ("all",), 0.0, (-0.3, 1.0)),
        Knob(f"MN9 excitatory premotor drive ({excite.size})", "drive", ids(excite), 0.0, (0.0, 30.0)),
        Knob(f"MN9 inhibitory premotor drive ({inhibit.size})", "drive", ids(inhibit), 0.0, (0.0, 30.0)),
        Knob(f"premotor gate drive ({gate.size})", "drive", ids(gate), 0.0, (0.0, 30.0)),
        Knob("MN9 drive", "drive", ("type", ("MN9",)), 0.0, (0.0, 40.0)),
        Knob("SEZ cholinergic depression", "depression", SEZ_CHOLINERGIC, 0.0, (0.0, 0.8)),
        Knob("SEZ cholinergic recovery", "recovery", SEZ_CHOLINERGIC, 300.0, (50.0, 1500.0)),
        Knob(f"MN9 excitatory premotor threshold ({excite.size})", "threshold", ids(excite), 0.0, (-15.0, 5.0)),
        Knob("LN drive", "drive", ("class", "ALLN"), 0.0, (-5.0, 10.0)),  # the lobe's local neurons at rest
        Knob("SEZ cholinergic threshold", "threshold", SEZ_CHOLINERGIC, 0.0, (-6.0, 3.0)),  # the weak positives' relays
        # An unknown effective synaptic gain, not a measured release probability: one factor on
        # every output of the sweet receptor neurons, their commanded rates unchanged.
        Knob("sweet-GRN output efficacy", "static", ("type", tuple(reflexes.SUGAR)), 1.0, (0.2, 1.0)),
    ))  # fmt: skip


def feeding_pair(bench: Bench) -> Model:
    """`feeding` with a tonic drive on the GNG117 pair, the step-24 candidate's fourteenth knob
    ([the GNG117 pair](research/validation/feeding-pair.md)). Unsourced."""
    m = feeding(bench)
    return dataclasses.replace(m, name="feeding-pair", knobs=(
        *m.knobs, Knob("GNG117 drive", "drive", ("type", ("GNG117",)), 0.0, (-1.0, 1.0))))


def feeding_out(bench: Bench) -> Model:
    """`feeding-pair` with MN9's excitatory premotors' second resource recovering at its own
    constant; the arm's `@mn9out=SCALE` puts their edges onto MN9 on it
    ([the SEZ depression](research/validation/feeding-depression.md)). Unsourced."""
    m = feeding_pair(bench)
    ex = getattr(bench.g, "edge_x", None)
    if ex is None:
        msg = "feeding-out needs the arm's @mn9out"
        raise ValueError(msg)
    core = np.unique(bench.g.pre[ex == -2])  # the senders the arm put on their second resource
    ids = ("bodyId", tuple(str(i) for i in bench.g.neurons.bodyId.iloc[core]))
    return dataclasses.replace(m, name="feeding-out", knobs=(
        *m.knobs, Knob(f"MN9 output recovery ({core.size})", "recovery2", ids, 75.0, (10.0, 1000.0))))


def feeding_scoped(bench: Bench) -> Model:
    """`feeding-pair` with a threshold knob on MN9's descending premotors alone (descending
    superclass, 20 or more net synapses onto MN9): the redundancy branch's baseline, run with the
    premotor offsets and the SEZ depression at 0 ([redundancy](research/validation/feeding-redundancy.md)).
    Unsourced."""
    m = feeding_pair(bench)
    onto = np.asarray(anatomy(bench)[:, bench.g.select(reflexes.MN9)].sum(1)).ravel()
    cells = np.flatnonzero((bench.g.neurons.superclass.astype(str).to_numpy() == "descending_neuron") & (onto >= 20))
    ids = ("bodyId", tuple(str(i) for i in bench.g.neurons.bodyId.iloc[cells]))
    return dataclasses.replace(m, name="feeding-scoped", knobs=(
        *m.knobs, Knob(f"MN9 descending premotor threshold ({cells.size})", "threshold", ids, 0.0, (-15.0, 5.0))))


BUILT = {"feeding": feeding, "feeding-pair": feeding_pair, "feeding-out": feeding_out, "feeding-scoped": feeding_scoped}  # models whose cell groups need the bench's graph


def cells(c: connectome.Connectome, select: tuple) -> np.ndarray:
    """("all",); (column, value or values); ("prefix", column, prefixes); ("and", *selects); ("not", select)."""
    if select[0] == "all":
        return np.ones(c.n, bool)
    if select[0] == "and":
        return np.logical_and.reduce([cells(c, s) for s in select[1:]])
    if select[0] == "not":
        return ~cells(c, select[1])
    if select[0] == "prefix":
        return c.neurons[select[1]].fillna("").astype(str).str.startswith(select[2]).to_numpy()
    column, value = select
    return c.neurons[column].astype(str).isin(value if isinstance(value, tuple) else (value,)).to_numpy()


_TABLED: dict[type, type] = {}


def _tabled(base: type) -> type:
    """`base` carrying its own rule table as fields, so `silenced` (a `replace`) keeps it."""
    if base not in _TABLED:
        _TABLED[base] = dataclasses.make_dataclass(
            f"Tabled{base.__name__}",
            [("rule_names", tuple, dataclasses.field(default=())),
             ("rule_values", np.ndarray, dataclasses.field(default=None, repr=False)),
             # gpu.rule_tables' upload and family split, kept across the model's launches
             ("rule_memo", dict, dataclasses.field(default_factory=dict, repr=False, compare=False))],
            bases=(base,), frozen=True)  # fmt: skip
    return _TABLED[base]


def _share(base: connectome.Connectome, g: connectome.Connectome) -> None:
    """`g` reads `base`'s routing and terminal mask. The GPU keys its edge partitions and uploads
    on the routed arrays and reads the rule table from each graph, so only the table differs.
    Sound while knobs move per-cell fields alone: never routing, grading, signs or terminals.
    A graph with its own slow route (`matched.Adapted`) has no routing entry and needs none."""
    for cache in (lif._routed, lif._terminal):  # noqa: SLF001 - identity-keyed, finalized as lif does
        if id(base) in cache:
            cache[id(g)] = cache[id(base)]
            weakref.finalize(g, cache.pop, id(g), None)


@functools.cache
def _shiu() -> dict[str, float]:
    """Step 24's comparison, Shiu's model on MaleCNS (`heldout.criterion`), read once."""
    return heldout.criterion()


# ---- the constraints' trials ----
# Recorded resting rates, Hz, by family: the fly's rest is PN 1 to 5, LN 2 to 5, KC 0.1 with a
# threefold margin (gain-wall-experiments.md), outputs and MN9 silent within RETURN_HZ (operating.OUTPUT).
REST = {
    "ALPN": (("class", "ALPN"), (1.0, 5.0)),
    "ALLN": (("class", "ALLN"), (2.0, 5.0)),
    "KC": (("class", "Kenyon_Cell"), (0.0, 0.3)),
    "outputs": (("superclass", tuple(operating.OUTPUT)), (0.0, reflexes.RETURN_HZ)),
    "MN9": (("type", ("MN9",)), (0.0, reflexes.RETURN_HZ)),  # read in the screen's paired blank
}
POOLED = ("MN9",)  # rest rows read as one rate over every seed's window, not seed by seed
TRIAL_NAMES = ("rest", "sugar", "sugar and bitter", "bitter", "weak sugar", "loom", "quiet", "odour")
SETTLE_MS = 1.0  # the session's first run: its baseline, then this much trial


class Bench:
    """One arm held open across candidates (a context manager, since `matched.spec` holds lif's
    tables): its graph and routing, trials, selections, identity and reachability matrix."""

    def __init__(self, c: connectome.Connectome, arm: str = "ref", seeds: int = 3, seed0: int = 0) -> None:
        self.arm, self.seeds = arm, seeds
        self.wire = None  # graph -> graph: a caller's mechanisms on the built table's own wiring
        self.seed_list = range(seed0, seed0 + seeds)  # a verification reads seeds a fit never saw
        self._spec = matched.spec(c, arm)

    def __enter__(self) -> Bench:
        g, p = self.g, self.p = self._spec.__enter__()
        lif.routed(g)
        self.free = np.flatnonzero(~lif.terminals(g))
        self.trials = reflexes.trials(g, p, 0)  # stimuli and durations; the seeds are the session's
        rows = heldout.load()
        self.conds = [*rows[rows.assay.isin(["screen", "grooming"])].itertuples(),
                      *rows[rows.assay == "ir94e"].itertuples()]  # fmt: skip
        sugar = g.select(reflexes.SUGAR)
        self.stimuli = []
        for r in self.conds:
            types = g.select(list(r.types))
            if r.assay == "ir94e":
                self.stimuli.append((1000, (lif.Stimulus(sugar, 20 if "20 Hz" in r.condition else 100, 200, 800),
                                            lif.Stimulus(types, heldout.DRIVE_HZ["ir94e"], 200, 800, driven=True))))
            else:
                self.stimuli.append((600, (lif.Stimulus(types, heldout.DRIVE_HZ[r.assay], 100, 600, driven=True),)))
        self.readouts = [g.select(list(r.readout)) for r in self.conds]
        self.probe = np.unique(np.concatenate(self.readouts)).astype(np.int32)  # MN9, aBN1, aDN1
        self.row = {int(cell): i for i, cell in enumerate(self.probe)}
        self.rest_cells = {name: np.flatnonzero(cells(g, sel)) for name, (sel, _) in REST.items()}
        self.ipsi = encoders.gf(g)
        self.recorded = lif.family_mask(g, {sel for sel, _ in lif.R_IN.values()})  # R_IN's own R
        self._cells: dict[tuple, np.ndarray] = {}
        self._rules: dict[lif.Params, dict[str, np.ndarray]] = {}
        self._signed: sp.csr_matrix | None = None
        return self

    def __exit__(self, *exc: object) -> None:
        self._spec.__exit__(*exc)

    @functools.cached_property
    def identity(self) -> dict:  # hashed when a report asks: a second on the whole graph
        return model_identity.identity(self.g, self.p)

    def select(self, select: tuple) -> np.ndarray:
        if select not in self._cells:
            self._cells[select] = cells(self.g, select)
        return self._cells[select]

    def rules(self, p: lif.Params) -> dict[str, np.ndarray]:
        """`lif.rules` at `p`, whose leak is solved under the drive at `p`'s inhibition as the
        reference solves it; lif's per-Params leak entry is dropped, so a fit stays bounded."""
        if p not in self._rules:
            if len(self._rules) >= 4:  # noqa: PLR2004 - the probe's few Params, recent first
                self._rules.pop(next(iter(self._rules)))
            self._rules[p] = lif.rules(self.g, p)
            if p != self.p:
                lif._leaks.get(id(self.g.reference), (None, {}))[1].pop(p, None)  # noqa: SLF001
        return self._rules[p]

    def build(self, model: Model) -> tuple[connectome.Connectome, lif.Params]:
        """The model's graph and Params: its own rule table on the bench's wiring and routing."""
        if model.arm != self.arm:
            raise ValueError(f"{model.name} is arm {model.arm}; the bench holds {self.arm}")
        p = self.p
        for k in model.knobs:
            if FIELDS[k.field][0] is None:
                p = dataclasses.replace(p, inh_ratio=p.inh_ratio * 10**k.value)
        rules = dict(self.rules(p))
        for k in model.knobs:
            column = FIELDS[k.field][0]
            if column is None or (not k.value and k.field not in SET):
                continue
            moved = {"resistance": lambda v: v * 10**k.value, "depression": lambda v: np.full_like(v, k.value),
                     "static": lambda v: np.full_like(v, k.value),
                     "size": lambda v: np.where(self.recorded, v, v * (self.g.in_synapses / matched.ANCHOR_N) ** k.value),
                     "recovery": lambda v: np.full_like(v, np.exp(-p.dt / k.value)),
                     "recovery2": lambda v: np.full_like(v, np.exp(-p.dt / k.value)),
                     "adaptation": lambda v: np.full_like(v, k.value),
                     "efficacy": lambda v: np.full_like(v, k.value),
                     "presynaptic": lambda v: np.where(v > 0, k.value, v)}.get(
                         k.field, lambda v: v + k.value)(rules[column])  # fmt: skip
            rules[column] = np.where(self.select(k.select), moved, rules[column])
            if k.field in ("depression", "recovery"):  # the resource starts at its new equilibrium
                sel = self.select(k.select)
                hz, tau = lif.spontaneous(self.g) / 1000, -p.dt / np.log(np.minimum(rules["ad"], 1 - 1e-12))
                rules["x0"] = np.where(sel, 1 / (1 + rules["release"] * hz * tau), rules["x0"])
            if k.field == "presynaptic" and k.value <= 0:
                msg = "presyn is also the terminal's flag: zero would end its gs as well as its gb"
                raise ValueError(msg)
            if k.field == "adaptation" and (rules["presyn"][self.select(k.select)] != 0).any():
                msg = "adaptation shares gb with presynaptic modulation; refused on presynaptic terminals"
                raise ValueError(msg)
            if k.field == "recovery2":  # spends as the first resource, from its own equilibrium
                sel = self.select(k.select)
                hz = lif.spontaneous(self.g) / 1000
                rules["release2"] = np.where(sel, rules["release"], rules["release2"])
                rules["x20"] = np.where(sel, 1 / (1 + rules["release2"] * hz * k.value), rules["x20"])
            if k.field == "static":  # no depletion, no recovery: the factor holds for the run
                sel = self.select(k.select)
                rules["release"], rules["ad"] = np.where(sel, 0.0, rules["release"]), np.where(sel, 1.0, rules["ad"])
        kept = {f.name: getattr(self.g, f.name) for f in dataclasses.fields(self.g)
                if f.init and f.name not in ("reference", "reference_rows")}  # fmt: skip
        names = tuple(rules)
        g = _tabled(type(self.g))(**kept, rule_names=names, rule_values=np.stack([rules[k] for k in names], 1))
        _share(self.g, g)
        return (g if self.wire is None else self.wire(g)), p

    def signed(self) -> sp.csr_matrix:
        """The resolved fast weights, a modulatory sender's zero as the GPU runs them."""
        if self._signed is None:
            g = self.g
            fast = np.where(g.modulatory[g.pre], 0.0, lif.routed(g)[0].astype(float))
            self._signed = sp.csr_matrix((fast, (g.pre, g.post)), shape=(g.n, g.n))
        return self._signed


@dataclasses.dataclass
class Reading:
    """One model read on one settled baseline per seed."""

    identity: dict
    gate: list[dict[str, float]] = dataclasses.field(default_factory=list)  # reflexes.numbers per seed
    calls: pd.DataFrame | None = None  # seed, assay, condition, expected, predicted, value, ignited
    rest: dict[str, list[float]] = dataclasses.field(default_factory=dict)  # REST family -> Hz per seed
    rest_hz: np.ndarray | None = None  # per cell, mean over seeds, for reachability
    failure: str | None = None  # the ignition that stopped the read
    silenced: dict[str, list[tuple[float, float]]] = dataclasses.field(default_factory=dict)  # type -> (control, silenced) MN9 Hz per seed
    lobe: list[tuple] = dataclasses.field(default_factory=list)  # `matched_rows`
    stages: dict[str, float] = dataclasses.field(default_factory=dict)  # wall seconds per stage

    @property
    def seconds(self) -> float:
        return sum(self.stages.values())


def evaluate(bench: Bench, model: Model, *, stop: bool = False, only: set[int] | None = None) -> Reading:
    """Every constraint's reading: the gate's eight trials, then every held-out condition, forked
    from one settled baseline per seed, a launch at a time. Ignition in a gate trial stops the
    read; with `stop`, as a fit wants, ignition in a held-out condition stops it too. `only`
    names the held-out conditions to run (indices into `bench.conds`), every one if None."""
    clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        out.stages[name] = out.stages.get(name, 0.0) + now - clock
        clock = now

    g, p = bench.build(model)
    knobs = {k.name: (k.field, k.select, k.value) for k in model.knobs}
    # identity hashes lif's tables, not a graph's own; the knobs name what moved
    out = Reading(bench.identity | {"knobs": model_identity.digest(knobs)})
    lap("build")
    base = session.Session(g, p, bench.seed_list)
    if any(s.censored for s in base.run(SETTLE_MS)):
        out.failure = "ignites while settling"
        lap("settle")
        return out
    lap("settle")
    jobs = bench.trials
    runs: list = [None] * len(jobs)
    for ms in sorted({j.duration_ms for j in jobs}):
        idx = iter([i for i, j in enumerate(jobs) if j.duration_ms == ms])
        for launch in matched.branches(base, ms, [tuple(j.stimuli) for j in jobs if j.duration_ms == ms],
                                       bench.probe):  # fmt: skip
            hot = []
            for per_seed in launch:
                i = next(idx)
                runs[i] = per_seed
                if any(matched.ignited(s, bench.free, ms) for s in per_seed):
                    hot.append(TRIAL_NAMES[i])
            if hot:
                out.failure = f"ignites under {', '.join(hot)}"
                lap("gate")
                return out
    lap("gate")
    drive = encoders.direct_drive_mv(g, p, list(jobs[TRIAL_NAMES.index("loom")].stimuli), bench.ipsi)
    out.gate = [reflexes.numbers(g, p, [runs[i][k] for i in range(len(jobs))], drive)
                for k in range(bench.seeds)]  # fmt: skip
    mn9 = g.select(reflexes.MN9)
    for name in SILENCED:  # required's paired read: the gate's sugar trial against the type silenced
        cells = g.select(list(heldout.load().set_index("condition").types[name]))
        quiet = session.Session(g.silenced(cells), p, bench.seed_list)
        quiet.run(SETTLE_MS)
        t0 = quiet.t_ms  # the trial's time zero on the session's clock, as `matched.branches` shifts it
        sil = quiet.run(jobs[1].duration_ms, tuple(jobs[1].stimuli))
        out.silenced[name] = [(runs[1][k].rate(mn9, 250, 800), sil[k].rate(mn9, t0 + 250, t0 + 800))
                              for k in range(bench.seeds)]  # fmt: skip
    rest = runs[0]
    out.rest_hz = np.mean([np.bincount(s.neuron[(s.t_ms >= 0) & (s.t_ms < 500)], minlength=g.n) * 2.0
                           for s in rest], 0)  # fmt: skip
    out.rest = {name: [s.rate(sel, 0, 500) for s in rest] for name, sel in bench.rest_cells.items()}
    odour_ms = bench.trials[TRIAL_NAMES.index("odour")].duration_ms
    out.lobe = matched_rows(*matched_trial(g, p, bench.seed_list, odour_ms))
    controls = {20: runs[4], 100: runs[1]}  # weak and full sugar, the gate's own trials
    th = lif.rules(g, p)["v_th"][bench.probe]
    rest_p95 = [np.percentile(s.v[:, : round(500 / p.dt)], 95, axis=1) for s in rest]  # per seed
    del runs
    lap("numbers")
    calls = []
    # A screen call is paired with a blank fork (`heldout.fires`): forks draw their seed's one
    # background raster, so the blank is the run's exact control.
    blank = loud = None
    for ms in (600, 1000):
        chosen = [i for i, (d, _) in enumerate(bench.stimuli) if d == ms and (only is None or i in only)]
        pair = ms == 600 and bool(chosen)
        idx = iter([None] * pair + chosen)
        for launch in matched.branches(base, ms, [()] * pair + [bench.stimuli[i][1] for i in chosen], bench.probe):
            hot = False
            for per_seed in launch:  # reduced as it lands, its spikes released
                i = next(idx)
                if i is None:  # an ignited blank is no control: its seed's calls count as ignited
                    blank, loud = per_seed, [matched.ignited(s, bench.free, ms) for s in per_seed]
                    sel = bench.rest_cells["MN9"]  # MN9's rest in the assay's own window
                    out.rest["MN9"] = [s.rate(sel, *heldout.DRIVEN_MS) for s in blank]
                    continue
                r, readout = bench.conds[i], bench.readouts[i]
                for k, s in enumerate(per_seed):
                    n = b = 0
                    if r.assay == "ir94e":
                        ref = controls[20 if "20 Hz" in r.condition else 100][k].rate(readout, 250, 800)
                        value = s.rate(readout, 250, 800) / (ref or np.nan)
                        called = bool(value <= heldout.HALVED_BELOW)
                        closed = np.nan
                    else:
                        value = s.rate(readout, *heldout.DRIVEN_MS)
                        n, b = s.count(readout, *heldout.DRIVEN_MS), blank[k].count(readout, *heldout.DRIVEN_MS)
                        called = heldout.fires(s, blank[k], readout)
                        rows = [bench.row[int(x)] for x in readout]
                        p95 = np.percentile(s.v[rows, round(100 / p.dt) : round(600 / p.dt)], 95, axis=1)
                        gap_rest = np.maximum(th[rows] - rest_p95[k][rows], 0.1)
                        closed = 1.0 if called else float(np.clip((p95 - rest_p95[k][rows]) / gap_rest, 0, 1).max())
                    ignited = matched.ignited(s, bench.free, ms) or (r.assay != "ir94e" and loud[k])
                    hot |= ignited
                    calls.append((k, r.assay, r.condition, r.expected, called, value, ignited, closed, n, b))
            if hot and stop:
                out.failure = "ignites under a held-out condition"
                break
        if out.failure:
            break
    out.calls = pd.DataFrame(calls, columns=["seed", "assay", "condition", "expected", "predicted",
                                             "value", "ignited", "closed", "count", "blank"])  # fmt: skip
    lap("calls")
    return out


def read(bench: Bench, model: Model, *, stop: bool = False,
         only: set[int] | None = None) -> tuple[Reading, pd.DataFrame]:  # fmt: skip
    """`evaluate` and `constraints` on one clock: the path every caller reads a model by. The
    allocator's idle blocks go back first: on WDDM they are host commit, and a fit's candidates
    otherwise grow it past the job cap. With `only`, every unread call is entered as holding, so
    the loss is an exact lower bound on the full read's: violations are non-negative and the
    unread calls' assay shares and aggregates are the full set's."""
    gc.collect()
    parallel.release_gpu_cache()
    r = evaluate(bench, model, stop=stop, only=only)
    if only is not None and r.calls is not None:
        done = set(zip(r.calls.condition, r.calls.seed, strict=True))
        held = [(k, c.assay, c.condition, c.expected, c.expected, np.nan, False, 1.0, 0, 0)
                for c in bench.conds for k in range(bench.seeds) if (c.condition, k) not in done]  # fmt: skip
        r.calls = pd.concat([r.calls, pd.DataFrame(held, columns=r.calls.columns)], ignore_index=True)
        r.calls = r.calls.astype({"expected": bool, "predicted": bool, "ignited": bool})  # an empty read's are objects
    t0 = time.perf_counter()
    table = constraints(model, r)
    r.stages["score"] = time.perf_counter() - t0
    return r, table


def _outside(v: float, lo: float, hi: float) -> float:
    """Distance outside [lo, hi] over the violated bound's scale, `reflexes.objective`'s form."""
    if v < lo:
        return (lo - v) / (abs(lo) or 1)
    if v > hi:
        return (v - hi) / (abs(hi) or 1)
    return 0.0


def constraints(model: Model, r: Reading) -> pd.DataFrame:
    """One row per constraint: key, kind, value, interval, holds, violation, source, guide. An
    ignited held-out run is a wrong call and a stability failure, never credit. `guide` steers a
    search and never decides a row: a wrong "fires" call's unclosed share of its readout's rest
    gap, a wrong "silent" call's rate over 50 Hz, both a quarter of a call's weight."""
    out, guides = [], {}
    if r.failure:
        out.append(("model.stable", "stability", np.nan, 0, 0, False, 100.0, r.failure))
    for key, label, (lo, hi) in reflexes.CHECKS if r.gate else ():
        if key in MARGIN:  # a development fit's buffer above the bound, never an acceptance read's
            lo, label = lo + MARGIN[key], f"{label}; fit margin +{MARGIN[key]:g}"
        v = np.array([m[key] for m in r.gate], float)
        inside = (v >= lo) & (v <= hi)
        out.append((f"gate.{key}", "gate", float(np.median(v)), lo, hi, bool(inside.all()),
                    float(np.mean([_outside(x, lo, hi) for x in v])), f"reflexes.CHECKS: {label}"))  # fmt: skip
    out += r.lobe
    for name, pairs in r.silenced.items():  # required's surrogate: 0.8 x control - silenced, every seed
        m = np.array([0.8 * c_ - s_ for c_, s_ in pairs]) - MARGIN.get(f"required_{name}", 0.0)
        out.append((f"required.{name}", "gate", float(np.median(m)), 0.0, np.inf, bool((m >= 0).all()),
                    float(np.mean([_outside(x, 0.0, np.inf) for x in m])), f"development surrogate: 0.8 x sugar MN9 - with {name} silenced, Hz"))  # fmt: skip
    for name, (_, (lo, hi)) in REST.items() if r.rest else ():
        v = np.array(r.rest[name])
        if name in POOLED:  # a rate over every seed's blank: a short window's rare event is no rate
            se = v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else np.nan
            out.append((f"rest.{name}", "rest", float(v.mean()), lo, hi, bool(lo <= v.mean() <= hi),
                        _outside(float(v.mean()), lo, hi), f"pooled over {v.size} blanks, SE {se:.2f} Hz; any spike "
                        f"on {int((v > 0).sum())}; bound inherited from the outputs, no MN9 recording"))  # fmt: skip
            continue
        kind = "lobe" if name in ("ALPN", "ALLN") else "rest"  # the lobe's resting state is its subproblem
        out.append((f"rest.{name}", kind, float(np.median(v)), lo, hi, bool(((v >= lo) & (v <= hi)).all()),
                    float(np.mean([_outside(x, lo, hi) for x in v])), "recorded rest, solver.REST"))  # fmt: skip
    if r.calls is not None:
        calls = r.calls.assign(predicted=np.where(r.calls.ignited, ~r.calls.expected, r.calls.predicted))
        if "ir94e" in MARGIN:  # a development fit counts an Ir94e call right only past the cut by the margin
            ir = (calls.assay == "ir94e") & ~calls.ignited & calls.value.notna()
            past = np.where(calls.expected, calls.value <= heldout.HALVED_BELOW - MARGIN["ir94e"],
                            calls.value > heldout.HALVED_BELOW + MARGIN["ir94e"])
            calls = calls.assign(predicted=np.where(ir, np.where(past, calls.expected, ~calls.expected), calls.predicted))
        # A seed where MN9 fires under more than RUNAWAY of the screen's negatives has tipped the
        # premotor network into a local runaway the whole-brain ignition bound cannot see.
        neg = calls[(calls.assay == "screen") & ~calls.expected]
        flipped = (neg.groupby("seed").predicted.mean() > RUNAWAY) if len(neg) else pd.Series(dtype=bool)
        if flipped.any():
            share = float(flipped.mean())
            out.append(("model.premotor_regime", "stability", share, 0, 0, False, 10 * share,
                        f"MN9 fires under most negatives on {int(flipped.sum())} of {flipped.size} seeds"))  # fmt: skip
        hot = calls.groupby("condition", sort=False).ignited.any()
        if hot.any():
            share = float(calls.ignited.mean())
            out.append(("model.stable", "stability", share, 0, 0, False, 10 + 90 * share,
                        f"ignites under {', '.join(hot.index[hot][:8])}"
                        + (f" and {int(hot.sum()) - 8} more" if hot.sum() > 8 else "")))  # fmt: skip
        for (assay, cond), d in calls.groupby(["assay", "condition"], sort=False):
            right = (d.predicted == d.expected).mean()
            wrong = d[d.predicted != d.expected]
            if len(wrong) and assay != "ir94e":
                share = (1 - wrong.closed.where(~wrong.ignited, 0.0)) if d.expected.iloc[0] else np.minimum(wrong.value / 50, 1)
                guides[f"{assay}.{cond}"] = 0.25 * float(share.sum()) / len(d)
            want = "fires" if d.expected.iloc[0] != (assay == "ir94e") else "silent"
            out.append((f"{assay}.{cond}", "call", float(d.value.mean()), np.nan, np.nan, right == 1.0,
                        float(1 - right), f"Shiu 2024, {want}; right on {right:.0%} of seeds"))  # fmt: skip
        shiu = _shiu()
        mean = pd.DataFrame([heldout.summary(d) for _, d in calls.groupby("seed")]).mean()
        # the historical any-spike call beside the paired one: they differ only where a blank fires
        heard = np.where(calls.value.isna(), calls.predicted, calls["count"] > 0)  # an unread call holds
        spiked = calls.assign(predicted=np.where((calls.assay == "ir94e") | calls.ignited, calls.predicted, heard))
        anyspike = pd.DataFrame([heldout.summary(d) for _, d in spiked.groupby("seed")]).mean()
        for assay, v in mean.items() if not r.failure else ():  # a stopped read's calls are partial
            if assay != "mean":
                out.append((f"heldout.{assay}", "aggregate", float(v), shiu[assay], 1.0, v >= shiu[assay],
                            max(0.0, shiu[assay] - v), "Shiu's model on MaleCNS"))  # fmt: skip
                if assay != "ir94e":
                    out.append((f"heldout.{assay} any-spike", "reported", float(anyspike[assay]), shiu[assay], 1.0,
                                True, 0.0, "the historical any-spike call"))  # fmt: skip
    for k in model.knobs:
        lo, hi = k.limits()
        pinned = k.value <= lo + 0.02 * (hi - lo) or k.value >= hi - 0.02 * (hi - lo)
        out.append((f"knob.{k.name}", "knob", k.value, lo, hi, not pinned or k.value == 0.0, 0.0,
                    f"{k.field} over {k.select}; {k.source}"))  # fmt: skip
    table = pd.DataFrame(out, columns=["key", "kind", "value", "lo", "hi", "holds", "violation", "source"])
    reported = table.key.isin(REPORTED) | table.kind.isin(OPEN)  # shown, never decisive
    table.loc[reported, ["kind", "violation"]] = ["reported", 0.0]
    return table.assign(guide=table.key.map(guides).fillna(0.0))


def loss(table: pd.DataFrame) -> float:
    """Total violation, each held-out call weighted by its assay's share so every assay counts once."""
    calls = table.kind == "call"
    assay = table[calls].key.str.split(".").str[0]
    total = table.violation + table.guide
    return float(total[~calls].sum() + (total[calls] / assay.map(assay.value_counts())).sum())


# ---- reachability ----
def reachability(bench: Bench, rest_hz: np.ndarray | None) -> dict[str, tuple[str, str]]:
    """Positive calls the model's mechanisms do not reach, with the evidence and its strength.
    UNREACHABLE is a demonstrated exclusion: a modulatory source, whose spikes the kernels give
    no membrane effect. NO TWO-HOP ROUTE: a source that only inhibits, with no inhibitor of the
    readout among its targets; a longer or non-synaptic route is not excluded. INACTIVE AT REST:
    that two-hop disinhibition exists, and none of its intermediates fired at the measured rest;
    they may still fire during the assay."""
    a, g = bench.signed(), bench.g
    out = {}
    for r in bench.conds:
        if r.assay not in ("screen", "grooming") or not r.expected:
            continue
        src, readout = g.select(list(r.types)), g.select(list(r.readout))
        key = f"{r.assay}.{r.condition}"
        if g.modulatory[src].all():
            out[key] = ("UNREACHABLE", f"the source is {g.neurons.nt.iloc[src[0]]}: modulatory spikes "
                                       "reach no membrane in this model")  # fmt: skip
            continue
        first = np.asarray(a[src].sum(0)).ravel()
        if (first > 0).any():
            continue  # excitation leaves the source; whether enough arrives is the reading's
        onto = np.asarray(a[:, readout].sum(1)).ravel()
        dis = np.clip(-first, 0, None) * np.clip(-onto, 0, None)
        if not dis.sum():
            out[key] = ("NO TWO-HOP ROUTE", "the source only inhibits, and none of its targets inhibits "
                                            "the readout")  # fmt: skip
            continue
        via = np.flatnonzero(dis)
        hz = rest_hz[via] if rest_hz is not None else np.zeros(via.size)
        if (hz < 0.5).all():
            top = via[np.argsort(-dis[via])[:3]]
            out[key] = ("INACTIVE AT REST", f"the source only inhibits; its two-hop disinhibition, "
                                            f"{dis.sum():.0f} synapse products wide through "
                                            f"{', '.join(g.neurons.type.iloc[top])}, runs through {via.size} "
                                            "intermediates, none firing at the measured rest")  # fmt: skip
    return out


# ---- probing and fitting ----
def save(model: Model, value: float) -> None:
    """The model's knob values and loss under data/solver, so a fit resumes with --x."""
    path = f"{DATA}/solver/{model.name}-best.json"
    with open(path, "w", encoding="utf-8") as f:  # noqa: PTH123
        json.dump({"loss": value, "knobs": {k.name: k.value for k in model.knobs},
                   "x": model.x.tolist()}, f, indent=1)  # fmt: skip



BACKOFF = 3  # halvings of a move that ignites, so a probe reads the stable side of a cliff


def _unstable(table: pd.DataFrame) -> bool:
    return bool((table.kind == "stability").any())


def _move(bench: Bench, model: Model, i: int, step: float, only: set[int] | None = None,
          bound: float = np.inf, reader=None) -> tuple[float, Model, pd.DataFrame, int] | None:  # noqa: ANN001 # fmt: skip
    """Knob `i` moved by `step`, halved while the move ignites: the step taken, the model, its
    table and the reads it cost, or None where the knob sits at its limit. With `only`, a move is
    first read on that subset, and one whose lower bound reaches `bound` comes back unread whole."""
    lo, hi = model.knobs[i].limits()
    for reads in range(1, BACKOFF + 2):
        x = model.x.copy()
        x[i] = np.clip(x[i] + step, lo, hi)
        if x[i] == model.x[i]:
            return None
        m = model.at(x)
        if reader is not None:
            _, t = reader(bench, m)
            if not _unstable(t):
                break
            step /= 2
            continue
        if only is not None:
            _, t = read(bench, m, stop=True, only=only)
            if _unstable(t):  # the full read would ignite too
                step /= 2
                continue
            if loss(t) >= bound:
                return x[i] - model.x[i], m, t, reads  # pruned: it cannot beat the best
        _, t = read(bench, m, stop=True)
        if not _unstable(t):
            break
        step /= 2
    return x[i] - model.x[i], m, t, reads


def probe(bench: Bench, model: Model, table: pd.DataFrame) -> list[str]:
    """Each knob a quarter of its range up and down, halved off any ignition: the missed rows no
    stable move lowers, and the pairs where every move that helps one row hurts another."""
    eps = 1e-3
    v0 = table.set_index("key").violation
    moves = {}
    for i, k in enumerate(model.knobs):
        lo, hi = k.limits()
        for sign in (1, -1):
            got = _move(bench, model, i, sign * 0.25 * (hi - lo))
            if got is None:
                continue
            step, _, t, _ = got
            label = f"{k.name} {step:+.3g}" + (" (ignites)" if _unstable(t) else "")
            moves[label] = t.set_index("key").violation.groupby(level=0).max().reindex(v0.index).fillna(100.0) - v0
            print(f"  probed {label}: loss {loss(table):.3f} -> {loss(t):.3f}", flush=True)
    d = pd.DataFrame(moves)
    notes = []
    for key in table.key[~table.holds & table.kind.ne("knob")].unique():
        helps = d.columns[d.loc[key] < -eps]
        if not len(helps):
            notes.append(f"NO KNOB MOVES {key}: no stable move of {len(model.knobs)} knobs lowers its violation")
            continue
        hurt = (d[helps] > eps).all(axis=1)
        hurt = [h for h in hurt.index[hurt] if h != key]
        if hurt:
            notes.append(f"CONFLICT {key}: every move that helps it ({', '.join(helps)}) hurts {', '.join(hurt[:6])}")
    return notes


def fit(bench: Bench, model: Model, start: tuple[Reading, pd.DataFrame], evaluations: int,
        reader=None, free: set[int] | None = None, scale: float = 0.25) -> tuple[Model, Reading, pd.DataFrame]:  # noqa: ANN001 # fmt: skip
    """Compass search within the limits, minimizing `loss`: each knob up then down by its step
    (`scale` of its range at first), halved off ignition, the first improving move taken; every
    step halves when none improves.
    `reader` replaces the full read and its pruning, as the lobe's subproblem does; `free` names
    the knobs a fit may move (indices), every one if None."""
    best, (best_r, best_t) = model, start
    best_l = loss(best_t)
    step = np.array([scale * (hi - lo) if free is None or i in free else 0.0
                     for i, (lo, hi) in enumerate(k.limits() for k in model.knobs)])  # fmt: skip
    floor = np.where(step > 0, step / 32, np.inf)
    used = 0

    def subset(table: pd.DataFrame) -> set[int]:
        """Every positive, Ir94e and grooming row, and each negative wrong in `table`: a move is
        pruned on these alone, since a call that holds at the best is entered as holding."""
        wrong = set(table.key[(table.kind == "call") & ~table.holds])
        return {i for i, r in enumerate(bench.conds)
                if r.expected or r.assay != "screen" or f"{r.assay}.{r.condition}" in wrong}  # fmt: skip

    only = subset(best_t)
    while used < evaluations and ((step > floor) & (step > 0)).any():
        improved = False
        for i in np.flatnonzero((step > floor) & (step > 0)):
            for sign in (1, -1):
                got = _move(bench, best, i, sign * step[i], None if reader else only, best_l, reader)
                used += got[3] if got else 0
                if got is None or _unstable(got[2]) or loss(got[2]) >= best_l:
                    continue
                _, best, best_t, _ = got
                best_r, best_l, improved = None, loss(best_t), True
                only = subset(best_t)
                save(best, best_l)
                print(f"  {model.knobs[i].name} {got[0]:+.3g}: loss {best_l:.3f}, knobs "
                      f"{np.round(best.x, 2).tolist()}", flush=True)  # fmt: skip
                break
            if used >= evaluations:
                break
        if not improved:
            step /= 2
            print(f"  no move improves; steps halve to {np.round(step, 3).tolist()}", flush=True)
    if best_r is None:
        best_r, best_t = (reader or read)(bench, best)  # the winner read whole
    return best, best_r, best_t


# ---- the antennal lobe's matched assay ----
PSTH = f"{DATA}/bhandawat-2007/psth.parquet"  # learn2fly.build.build_bhandawat_psth
MATCHED_ODOUR = "ethyl butyrate"
# A matched row's band: Bhandawat's PN mean +- 2 SEM over his early epoch, at least +-10 Hz. The
# derived rows (`gate.odour_pn_inside`: Hallem's ORN rates through Fig. 6's across-odour curve)
# stay reported and no longer count toward a pass.
REPORTED = ("gate.odour_pn_inside", "gate.odour_pn_rms")
MARGIN: dict[str, float] = {}  # gate key -> Hz on its lower bound, or "ir94e" -> ratio past its cut, fits only
SILENCED: list[str] = []  # required types read paired in development fits (--silenced), e.g. Clavicle
RUNAWAY = 0.25  # the share of the screen's negatives firing MN9 on one seed that marks a local runaway
OPEN: set[str] = set()  # row kinds declared open subproblems: reported, out of the loss and the tally


@functools.cache
def _psth() -> pd.DataFrame:
    return pd.read_parquet(PSTH).query("odour == @MATCHED_ODOUR")


def matched_odour(g: connectome.Connectome) -> tuple[lif.Stimulus, ...]:
    """Bhandawat's own ethyl-butyrate ORN PSTHs, per ms from onset, into his seven recorded ORN
    types; every other ORN type at Hallem's rate (`operating.odour`), an assumption."""
    t0, t1 = operating.ODOUR_MS
    ms = np.arange(t1 - t0) / 1000
    hallem = operating.odour(g)
    out, recorded = [], []
    for glom, d in _psth()[lambda d: d.cell == "ORN"].groupby("glomerulus"):
        cells = g.select([f"ORN_{glom}"])
        if cells.size:
            out.append(lif.Stimulus(cells, np.clip(np.interp(ms, d.t_s, d.hz), 0, None), t0, t1))
            recorded.append(cells)
    rest = ~np.isin(hallem.neurons, np.concatenate(recorded))
    out.append(lif.Stimulus(hallem.neurons[rest], 1.0, t0, t1, np.asarray(hallem.scale)[rest]))
    return tuple(out)


def matched_graph(g: connectome.Connectome) -> connectome.Connectome:
    """`g` in Bhandawat's preparation: his seven recorded ORN types settle at their measured
    pre-odour rates, each resource starting at its equilibrium there; wiring and routing shared."""
    pre = _psth()[lambda d: (d.cell == "ORN") & (d.t_s < 0)].groupby("glomerulus").hz.mean()
    own = np.full(g.n, np.nan)
    for glom, hz in pre.items():
        own[g.select([f"ORN_{glom}"])] = hz
    rules = lif.rules(g, None)
    for x, u, a in (("x0", "release", "ad"), ("x20", "release2", "ad2")):  # both resources, fast and slow
        tau = -lif.Params.dt / np.log(np.minimum(rules[a], 1 - 1e-12))
        rules[x] = np.where(np.isnan(own), rules[x], 1 / (1 + rules[u] * np.nan_to_num(own) / 1000 * tau))
    names = tuple(rules)
    out = dataclasses.replace(g, neurons=g.neurons.assign(spontaneous_hz=own), rule_names=names,
                              rule_values=np.stack([rules[k] for k in names], 1), rule_memo={})  # fmt: skip
    _share(g, out)
    return out


def matched_trial(g: connectome.Connectome, p: lif.Params, seeds: range, ms: float,
                  probe: np.ndarray = np.empty(0, np.int32)) -> tuple[connectome.Connectome, list[lif.Spikes]]:  # fmt: skip
    """The matched odour on its own settled baseline: the graph read, and one run per seed."""
    gm = matched_graph(g)
    base = session.Session(gm, p, seeds)
    base.run(SETTLE_MS)
    return gm, next(matched.branches(base, ms, [matched_odour(gm)], probe))[0]


def matched_rows(g: connectome.Connectome, runs: list[lif.Spikes]) -> list[tuple]:
    """One row per recorded glomerulus: its PNs' early-epoch rate against Bhandawat's band."""
    a, z = (operating.ODOUR_MS[0] + t for t in reflexes.EARLY_MS)
    pn = _psth()[lambda d: (d.cell == "PN") & (d.t_s >= reflexes.EARLY_MS[0] / 1000) & (d.t_s < reflexes.EARLY_MS[1] / 1000)]
    rows = []
    for glom, d in pn.groupby("glomerulus"):
        cells = g.select([f"{glom}_adPN", f"{glom}_lPN", f"{glom}_vPN"])
        if not cells.size:
            continue
        mean, band = d.hz.mean(), max(2 * ((d.sem_hi - d.sem_lo) / 2).mean(), 10.0)
        v = np.array([s.rate(cells, a, z) for s in runs])
        lo, hi = mean - band, mean + band
        rows.append((f"lobe.{glom}", "lobe", float(v.mean()), lo, hi, bool(((v >= lo) & (v <= hi)).all()),
                     float(np.mean([_outside(x, lo, hi) for x in v])), "Bhandawat 2007 Supp Fig 2, ethyl butyrate, matched"))  # fmt: skip
    return rows


# ---- the antennal lobe as its own subproblem ----
ALPN, ALLN, ORN = ("class", "ALPN"), ("class", "ALLN"), ("class", "olfactory")


def olfaction(model: Model) -> Model:
    """`model` with the antennal lobe's knobs added at zero: PN and LN drive and threshold, PN
    resistance and inhibitory reversal, ORN release depression."""
    return dataclasses.replace(model, name=f"{model.name}+olfaction", knobs=(*model.knobs,
        Knob("PN drive", "drive", ALPN, 0.0, (-10.0, 15.0)),
        Knob("PN threshold", "threshold", ALPN, 0.0, (-10.0, 10.0)),
        Knob("PN resistance", "resistance", ALPN, 0.0, (-0.5, 0.5)),
        Knob("PN inhibitory reversal", "reversal", ALPN, 0.0, (-25.0, 10.0)),
        Knob("LN drive", "drive", ALLN, 0.0, (-10.0, 15.0)),
        Knob("LN threshold", "threshold", ALLN, 0.0, (-10.0, 10.0)),
        Knob("ORN depression", "depression", ORN, lif.ORN_SYNAPSE["K"][0], (0.0, 0.8)),  # the reference's
    ))  # fmt: skip


def read_olfaction(bench: Bench, model: Model, *, stop: bool = False,
                   only: set[int] | None = None) -> tuple[Reading, pd.DataFrame]:  # fmt: skip
    """The lobe alone: rest and the odour trial forked from one settled baseline per seed, read
    as each Bhandawat glomerulus's PN peak against its curve +- spread, the PN and LN rests, and
    the network during the odour. `stop` and `only` are the fit's and change nothing here."""
    del stop, only
    t0 = time.perf_counter()
    gc.collect()
    parallel.release_gpu_cache()
    g, p = bench.build(model)
    r = Reading(bench.identity | {"knobs": model_identity.digest({k.name: k.value for k in model.knobs})})
    base = session.Session(g, p, bench.seed_list)
    rows = []
    if any(s.censored for s in base.run(SETTLE_MS)):
        r.failure = "ignites while settling"
    else:
        rest_job, odour_job = bench.trials[0], bench.trials[TRIAL_NAMES.index("odour")]
        rest = next(matched.branches(base, rest_job.duration_ms, [tuple(rest_job.stimuli)]))[0]
        odour = next(matched.branches(base, odour_job.duration_ms, [tuple(odour_job.stimuli)]))[0]
        if any(matched.ignited(s, bench.free, odour_job.duration_ms) for s in odour + rest):
            r.failure = "ignites under the odour or at rest"
        else:
            r.rest = {name: [s.rate(sel, 0, 500) for s in rest] for name, sel in bench.rest_cells.items()}
            rows += matched_rows(*matched_trial(g, p, bench.seed_list, odour_job.duration_ms))
            net = np.array([s.rate(bench.free, operating.ODOUR_MS[0], reflexes.ODOUR_END_MS) for s in odour])
            rows.append(("gate.odour_net_hz", "gate", float(net.mean()), -np.inf, reflexes.IGNITED_HZ,
                         bool((net <= reflexes.IGNITED_HZ).all()), float(np.mean([_outside(x, -np.inf, reflexes.IGNITED_HZ) for x in net])),
                         "network under the odour"))  # fmt: skip
    table = constraints(model, r)
    table = pd.concat([table[table.kind != "knob"], pd.DataFrame(rows, columns=table.columns[:8]).assign(guide=0.0),
                       table[table.kind == "knob"]], ignore_index=True)  # fmt: skip
    r.stages["olfaction"] = time.perf_counter() - t0
    return r, table


# ---- traces: named cells under named conditions ----
def trace(bench: Bench, model: Model, conditions: dict[str, tuple], cells: dict[str, np.ndarray],
          ms: float = 600.0, window: tuple[float, float] = (100.0, 600.0)) -> pd.DataFrame:  # fmt: skip
    """Per condition and cell group: Hz over `window`, and the p95 voltage's mV under threshold,
    the group's nearest cell, both averaged over seeds; forked from one settled baseline."""
    g, p = bench.build(model)
    th = lif.rules(g, p)["v_th"]
    probe = np.unique(np.concatenate(list(cells.values()))).astype(np.int32)
    row = {int(x): i for i, x in enumerate(probe)}
    base = session.Session(g, p, bench.seed_list)
    if any(s.censored for s in base.run(SETTLE_MS)):
        return pd.DataFrame([("settle", "", np.nan, np.nan, True)], columns=["condition", "cells", "hz", "under_mv", "ignited"])
    got = [per for launch in matched.branches(base, ms, list(conditions.values()), probe) for per in launch]
    a, b = round(window[0] / p.dt), round(window[1] / p.dt)
    out = []
    for name, per_seed in zip(conditions, got, strict=True):
        ignited = any(matched.ignited(s, bench.free, ms) for s in per_seed)
        for label, idx in cells.items():
            rows = [row[int(x)] for x in idx]
            under = np.mean([(th[idx] - np.percentile(s.v[rows, a:b], 95, axis=1)).min() for s in per_seed])
            out.append((name, label, np.mean([s.rate(idx, *window) for s in per_seed]), under, ignited))
    return pd.DataFrame(out, columns=["condition", "cells", "hz", "under_mv", "ignited"])


SCAPULA, ROUNDUP, PHANTOM = ("type", ("GNG087",)), ("type", ("GNG108",)), ("type", ("GNG229",))


def gating(bench: Bench, scapula_mv: float, roundup_mv: float, extra: tuple[Knob, ...] = ()) -> dict[str, object]:
    """Test 1 of mechanisms.md: tonic drive into Roundup restrained by an active Scapula. The
    signature: at rest Roundup and MN9 quiet and Scapula firing; Phantom suppresses Scapula and
    releases Roundup and MN9; Scapula silenced releases them; no tonic drive, no release."""
    def model(s_mv: float, r_mv: float) -> Model:
        return Model("gating", bench.arm, (*extra, Knob("Scapula drive", "drive", SCAPULA, s_mv, (-40, 40)),
                                           Knob("Roundup drive", "drive", ROUNDUP, r_mv, (-40, 40))))  # fmt: skip
    cells = {"Scapula": bench.select(SCAPULA).nonzero()[0], "Roundup": bench.select(ROUNDUP).nonzero()[0],
             "MN9": bench.g.select(reflexes.MN9)}  # fmt: skip
    phantom = bench.select(PHANTOM).nonzero()[0]
    conditions = {"rest": (), "Phantom": (lif.Stimulus(phantom, 50, 100, 600, driven=True),)}
    t = {name: trace(bench, m, conditions, cells).set_index(["condition", "cells"]) for name, m in {
        "gated": model(scapula_mv, roundup_mv), "Scapula silenced": model(-30.0, roundup_mv),
        "no tonic drive": model(scapula_mv, 0.0)}.items()}  # fmt: skip
    hz = lambda v, cond, cell: float(t[v].loc[(cond, cell), "hz"])  # noqa: E731
    checks = {
        "rest: Scapula fires, Roundup and MN9 quiet": hz("gated", "rest", "Scapula") > 1
        and hz("gated", "rest", "Roundup") == 0 and hz("gated", "rest", "MN9") == 0,
        "Phantom: Scapula falls, Roundup and MN9 fire": hz("gated", "Phantom", "Scapula") < 0.5 * hz("gated", "rest", "Scapula")
        and hz("gated", "Phantom", "Roundup") > 0 and hz("gated", "Phantom", "MN9") > 0,
        "Scapula silenced: Roundup and MN9 fire at rest": hz("Scapula silenced", "rest", "Roundup") > 0
        and hz("Scapula silenced", "rest", "MN9") > 0,
        "no tonic drive: Phantom releases nothing": hz("no tonic drive", "Phantom", "MN9") == 0,
    }  # fmt: skip
    return {"traces": pd.concat(t, names=["variant"]), "checks": checks, "passes": all(checks.values())}


# ---- the report ----
def report(model: Model, r: Reading, table: pd.DataFrame, reach: dict[str, tuple[str, str]],
           notes: list[str] = ()) -> None:  # fmt: skip
    stages = ", ".join(f"{k} {v:.1f}" for k, v in r.stages.items())
    print(f"\n== {model.name}: arm {model.arm}, rules {r.identity['rules']}, graph {r.identity['graph']}, "
          f"knobs {r.identity['knobs']}, {r.seconds:.1f} s ({stages}), loss {loss(table):.3f}")  # fmt: skip
    for k in model.knobs:
        print(f"   knob {k.name}: {k.value:+.2f} in {k.limits()} ({k.field}, {k.source})")
    for row in table[table.kind == "stability"].itertuples():
        print(f"   UNSTABLE: {row.source}" + ("; the read stopped there" if r.failure else ""))
    for key, (kind, why) in reach.items():
        print(f"   {kind} {key}: {why}")
    for row in table[~table.holds & table.kind.isin(["gate", "rest", "aggregate", "odour", "lobe"])].itertuples():
        print(f"   MISS {row.key}: {row.value:.3g} outside [{row.lo:g}, {row.hi:g}] ({row.source})")
    calls = table[(table.kind == "call") & ~table.holds & ~table.key.isin(reach)]
    for want in ("fires", "silent"):
        bad = calls[calls.source.str.contains(f", {want};")]
        if len(bad):
            closed = {k: 1 - 4 * g for k, g in zip(bad.key, bad.guide, strict=True)} if want == "fires" else {}
            print(f"   MISS calls that should be {want} ({len(bad)}): " + ", ".join(
                f"{k.split('.', 1)[1]} {v:.2g}" + (f" (closes {closed[k]:.0%} of the rest gap)" if k in closed else "")
                for k, v in zip(bad.key, bad.value, strict=True)))  # fmt: skip
    for row in table[(table.kind == "knob") & ~table.holds].itertuples():
        print(f"   ABSORBING {row.key}: pinned at {row.value:+.2f}, the edge of [{row.lo:g}, {row.hi:g}]")
    if r.calls is not None and len(r.calls):
        d = r.calls[r.calls.assay == "screen"]
        diff = d["count"] - d.blank
        side = lambda m: f"{diff[m].mean():+.2f} ({(diff[m] > 0).mean():.0%} +, {(diff[m] == 0).mean():.0%} 0, {(diff[m] < 0).mean():.0%} -)"  # noqa: E731
        print(f"   paired screen counts, stimulus minus blank: positives {side(d.expected)}, negatives "
              f"{side(~d.expected)}; blank readout spikes per seed {d.groupby('seed').blank.first().tolist()}")  # fmt: skip
    for note in notes:
        print(f"   {note}")
    for row in table[table.kind == "reported"].itertuples():
        print(f"   reported {row.key}: {row.value:.3g} (derived benchmark, not decisive)")
    scored = table[~table.kind.isin(["knob", "reported"])]
    print(f"   holds {int(scored.holds.sum())} of {len(scored)}; required is read by `matched arm`, not here")


def diagnose(bench: Bench, model: Model, reading: tuple[Reading, pd.DataFrame] | None = None,
             notes: list[str] = ()) -> tuple[Reading, pd.DataFrame]:  # fmt: skip
    """`model` read (or its reading reused), scored and reported."""
    r, table = reading or read(bench, model)
    report(model, r, table, reachability(bench, r.rest_hz), notes)
    return r, table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="reference", choices=sorted([*MODELS, *BUILT]))
    ap.add_argument("--arm", nargs="+", help="knobless models of these `matched.spec` arms instead")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0, help="the first seed; a verification starts past a fit's")
    ap.add_argument("--probe", action="store_true", help="move each knob and name dead rows and conflicts")
    ap.add_argument("--fit", type=int, default=0, metavar="EVALUATIONS", help="fit the knobs, then diagnose")
    ap.add_argument("--step", type=float, default=0.25, help="the fit's first step, a share of each knob's range")
    ap.add_argument("--freeze", default="", help="knob indices the fit holds, comma-separated")
    ap.add_argument("--silenced", nargs="*", default=[], help="development: required types read paired, e.g. Clavicle")
    ap.add_argument("--margin", nargs="*", default=[], metavar="KEY=HZ",
                    help="development fits only: raise these gate rows' lower bounds, e.g. bitter_margin=1")
    ap.add_argument("--base", help="run --model on this `matched.spec` arm, e.g. ref@excite=GNG642+GNG643")
    ap.add_argument("--olfaction", type=int, default=0, metavar="EVALUATIONS",
                    help="add the lobe's knobs to --model at --x and fit them on the lobe's read alone")
    ap.add_argument("--open", nargs="*", default=[], help="row kinds declared open, e.g. lobe: reported only")
    ap.add_argument("--x", help="the model's knob values, comma-separated (a saved fit's 'x')")
    ap.add_argument("--scorecard", action="store_true",
                    help="the model at --x through the scorecard's whole-brain rows, seeds from --seed0")
    ap.add_argument("--gating", nargs=2, type=float, metavar=("SCAPULA_MV", "ROUNDUP_MV"),
                    help="mechanisms.md test 1 at these tonic drives, on the reference")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    OPEN.update(a.open)
    MARGIN.update({k: float(v) for k, v in (m.split("=") for m in a.margin)})
    SILENCED.extend(a.silenced)
    c = connectome.load()
    if a.gating:
        with Bench(c, "ref", a.seeds) as bench:
            got = gating(bench, *a.gating)
        print(got["traces"].round(2).to_string())
        for name, ok in got["checks"].items():
            print(f"   {'holds' if ok else 'MISS '} {name}")
        return
    for model in [Model(arm, arm) for arm in a.arm] if a.arm else [MODELS.get(a.model, Model(a.model))]:
        if a.base:
            model = dataclasses.replace(model, arm=a.base)
        with Bench(c, model.arm, a.seeds, a.seed0) as bench:
            model = BUILT[a.model](bench) if not a.arm and a.model in BUILT else model
            model = dataclasses.replace(model, arm=bench.arm)
            if a.x:
                model = model.at(np.array([float(v) for v in a.x.split(",")]))
            if a.scorecard:  # gate, held-out with required, loom and propagation on the identity
                from learn2fly.validation import scorecard  # noqa: PLC0415 - only this mode reads it
                g, p = bench.build(model)
                rows = scorecard.whole_brain(scorecard.Model(g, p, *[None] * 7), range(a.seed0, a.seed0 + a.seeds))
                for key, row in rows.items():
                    vs = "" if row.comparison is None else f" (comparison {row.comparison:.3f})"
                    print(f"   {scorecard.verdict(row):6s} {key}: {row.shown}{vs}")
                return
            start = diagnose(bench, model)
            if a.olfaction:
                model = olfaction(model)
                start = read_olfaction(bench, model)
                report(model, *start, {})
                lobe = set(range(len(model.knobs) - 7, len(model.knobs)))  # `olfaction`'s seven
                best, *reading = fit(bench, model, start, a.olfaction, read_olfaction, lobe)
                report(best, *reading, {})
                diagnose(bench, best)  # the whole model at the lobe's fit
                return
            if a.probe and model.knobs:
                diagnose(bench, model, start, probe(bench, model, start[1]))
            if a.fit and model.knobs:
                held = {int(i) for i in a.freeze.split(",") if i}
                free = {i for i in range(len(model.knobs)) if i not in held} if held else None
                best, *reading = fit(bench, model, start, a.fit, free=free, scale=a.step)
                diagnose(bench, best, tuple(reading))


if __name__ == "__main__":
    main()
