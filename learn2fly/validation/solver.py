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
import functools
import time
import weakref
import numpy as np
import pandas as pd
import scipy.sparse as sp

from learn2fly.core import connectome, lif, model_identity, session
from learn2fly.olfaction import operating
from learn2fly.validation import heldout, matched, reflexes
from learn2fly.vision import encoders

# ---- the model ----
FIELDS = {  # knob field -> (lif.rules column, how the value moves it)
    "threshold": ("v_th", "mV added"),
    "drive": ("v_rest", "mV added: a tonic depolarisation the leak relaxes to"),
    "resistance": ("r", "log10 factor"),
    "reversal": ("e_i", "mV added"),
    "inhibition": (None, "log10 factor on Params.inh_ratio, every inhibitory synapse"),
}


@dataclasses.dataclass(frozen=True)
class Knob:
    """One dial: `field` moved by `value` over the cells `select` names."""

    name: str
    field: str
    select: tuple = ("all",)  # ("superclass", name or names), ("type", names) or ("all",)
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


def cells(c: connectome.Connectome, select: tuple) -> np.ndarray:
    if select[0] == "all":
        return np.ones(c.n, bool)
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
    """Shiu's published column under `heldout.score`'s rules: three spreadsheets parsed once."""
    return heldout.summary(heldout.shiu())


# ---- the constraints' trials ----
# Recorded resting rates, Hz, by family: the fly's rest is PN 1 to 5, LN 2 to 5, KC 0.1 with a
# threefold margin (gain-wall-experiments.md), outputs silent within RETURN_HZ (operating.OUTPUT).
REST = {
    "ALPN": (("class", "ALPN"), (1.0, 5.0)),
    "ALLN": (("class", "ALLN"), (2.0, 5.0)),
    "KC": (("class", "Kenyon_Cell"), (0.0, 0.3)),
    "outputs": (("superclass", tuple(operating.OUTPUT)), (0.0, reflexes.RETURN_HZ)),
}
TRIAL_NAMES = ("rest", "sugar", "sugar and bitter", "bitter", "weak sugar", "loom", "quiet", "odour")
SETTLE_MS = 1.0  # the session's first run: its baseline, then this much trial


class Bench:
    """One arm held open across candidates (a context manager, since `matched.spec` holds lif's
    tables): its graph and routing, trials, selections, identity and reachability matrix."""

    def __init__(self, c: connectome.Connectome, arm: str = "ref", seeds: int = 3) -> None:
        self.arm, self.seeds = arm, seeds
        self._spec = matched.spec(c, arm)

    def __enter__(self) -> Bench:
        g, p = self.g, self.p = self._spec.__enter__()
        lif.routed(g)
        self.free = np.flatnonzero(~lif.terminals(g))
        self.identity = model_identity.identity(g, p)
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
        self.rest_cells = {name: np.flatnonzero(cells(g, sel)) for name, (sel, _) in REST.items()}
        self.ipsi = encoders.gf(g)
        self._cells: dict[tuple, np.ndarray] = {}
        self._rules: dict[lif.Params, dict[str, np.ndarray]] = {}
        self._signed: sp.csr_matrix | None = None
        return self

    def __exit__(self, *exc: object) -> None:
        self._spec.__exit__(*exc)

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
            if column is not None and k.value:
                shifted = rules[column] * 10**k.value if k.field == "resistance" else rules[column] + k.value
                rules[column] = np.where(self.select(k.select), shifted, rules[column])
        kept = {f.name: getattr(self.g, f.name) for f in dataclasses.fields(self.g)
                if f.init and f.name not in ("reference", "reference_rows")}  # fmt: skip
        names = tuple(rules)
        g = _tabled(type(self.g))(**kept, rule_names=names, rule_values=np.stack([rules[k] for k in names], 1))
        _share(self.g, g)
        return g, p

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
    stages: dict[str, float] = dataclasses.field(default_factory=dict)  # wall seconds per stage

    @property
    def seconds(self) -> float:
        return sum(self.stages.values())


def evaluate(bench: Bench, model: Model, *, stop: bool = False) -> Reading:
    """Every constraint's reading: the gate's eight trials, then every held-out condition, forked
    from one settled baseline per seed, a launch at a time. Ignition in a gate trial stops the
    read; with `stop`, as a fit wants, ignition in a held-out condition stops it too."""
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
    base = session.Session(g, p, range(bench.seeds))
    if any(s.censored for s in base.run(SETTLE_MS)):
        out.failure = "ignites while settling"
        lap("settle")
        return out
    lap("settle")
    jobs = bench.trials
    runs: list = [None] * len(jobs)
    for ms in sorted({j.duration_ms for j in jobs}):
        idx = iter([i for i, j in enumerate(jobs) if j.duration_ms == ms])
        for launch in matched.branches(base, ms, [tuple(j.stimuli) for j in jobs if j.duration_ms == ms]):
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
    rest = runs[0]
    out.rest_hz = np.mean([np.bincount(s.neuron[(s.t_ms >= 0) & (s.t_ms < 500)], minlength=g.n) * 2.0
                           for s in rest], 0)  # fmt: skip
    out.rest = {name: [s.rate(sel, 0, 500) for s in rest] for name, sel in bench.rest_cells.items()}
    controls = {20: runs[4], 100: runs[1]}  # weak and full sugar, the gate's own trials
    del runs
    lap("numbers")
    calls = []
    for ms in (600, 1000):
        idx = iter([i for i, (d, _) in enumerate(bench.stimuli) if d == ms])
        for launch in matched.branches(base, ms, [st for d, st in bench.stimuli if d == ms]):
            hot = False
            for per_seed in launch:  # reduced as it lands, its spikes released
                i = next(idx)
                r, readout = bench.conds[i], bench.readouts[i]
                for k, s in enumerate(per_seed):
                    if r.assay == "ir94e":
                        ref = controls[20 if "20 Hz" in r.condition else 100][k].rate(readout, 250, 800)
                        value = s.rate(readout, 250, 800) / (ref or np.nan)
                        called = bool(value <= heldout.HALVED_BELOW)
                    else:
                        value = s.rate(readout, 100, 600)
                        called = bool(value > 0)
                    ignited = matched.ignited(s, bench.free, ms)
                    hot |= ignited
                    calls.append((k, r.assay, r.condition, r.expected, called, value, ignited))
            if hot and stop:
                out.failure = "ignites under a held-out condition"
                break
        if out.failure:
            break
    out.calls = pd.DataFrame(calls, columns=["seed", "assay", "condition", "expected", "predicted",
                                             "value", "ignited"])  # fmt: skip
    lap("calls")
    return out


def read(bench: Bench, model: Model, *, stop: bool = False) -> tuple[Reading, pd.DataFrame]:
    """`evaluate` and `constraints` on one clock: the path every caller reads a model by."""
    r = evaluate(bench, model, stop=stop)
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
    """One row per constraint: key, kind, value, interval, holds, violation, source. An ignited
    held-out run is a wrong call and a stability failure, never credit."""
    out = []
    if r.failure:
        out.append(("model.stable", "stability", np.nan, 0, 0, False, 100.0, r.failure))
    for key, label, (lo, hi) in reflexes.CHECKS if r.gate else ():
        v = np.array([m[key] for m in r.gate], float)
        inside = (v >= lo) & (v <= hi)
        out.append((f"gate.{key}", "gate", float(np.median(v)), lo, hi, bool(inside.all()),
                    float(np.mean([_outside(x, lo, hi) for x in v])), f"reflexes.CHECKS: {label}"))  # fmt: skip
    for name, (_, (lo, hi)) in REST.items() if r.rest else ():
        v = np.array(r.rest[name])
        out.append((f"rest.{name}", "rest", float(np.median(v)), lo, hi, bool(((v >= lo) & (v <= hi)).all()),
                    float(np.mean([_outside(x, lo, hi) for x in v])), "recorded rest, solver.REST"))  # fmt: skip
    if r.calls is not None:
        calls = r.calls.assign(predicted=np.where(r.calls.ignited, ~r.calls.expected, r.calls.predicted))
        hot = calls.groupby("condition", sort=False).ignited.any()
        if hot.any():
            share = float(calls.ignited.mean())
            out.append(("model.stable", "stability", share, 0, 0, False, 10 + 90 * share,
                        f"ignites under {', '.join(hot.index[hot][:8])}"
                        + (f" and {int(hot.sum()) - 8} more" if hot.sum() > 8 else "")))  # fmt: skip
        for (assay, cond), d in calls.groupby(["assay", "condition"], sort=False):
            right = (d.predicted == d.expected).mean()
            want = "fires" if d.expected.iloc[0] != (assay == "ir94e") else "silent"
            out.append((f"{assay}.{cond}", "call", float(d.value.mean()), np.nan, np.nan, right == 1.0,
                        float(1 - right), f"Shiu 2024, {want}; right on {right:.0%} of seeds"))  # fmt: skip
        shiu = _shiu()
        mean = pd.DataFrame([heldout.summary(d) for _, d in calls.groupby("seed")]).mean()
        for assay, v in mean.items() if not r.failure else ():  # a stopped read's calls are partial
            if assay != "mean":
                out.append((f"heldout.{assay}", "aggregate", float(v), shiu[assay], 1.0, v >= shiu[assay],
                            max(0.0, shiu[assay] - v), "Shiu 2024's column"))  # fmt: skip
    for k in model.knobs:
        lo, hi = k.limits()
        pinned = k.value <= lo + 0.02 * (hi - lo) or k.value >= hi - 0.02 * (hi - lo)
        out.append((f"knob.{k.name}", "knob", k.value, lo, hi, not pinned or k.value == 0.0, 0.0,
                    f"{k.field} over {k.select}; {k.source}"))  # fmt: skip
    return pd.DataFrame(out, columns=["key", "kind", "value", "lo", "hi", "holds", "violation", "source"])


def loss(table: pd.DataFrame) -> float:
    """Total violation, each held-out call weighted by its assay's share so every assay counts once."""
    calls = table.kind == "call"
    assay = table[calls].key.str.split(".").str[0]
    return float(table.violation[~calls].sum() + (table.violation[calls] / assay.map(assay.value_counts())).sum())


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
BACKOFF = 3  # halvings of a move that ignites, so a probe reads the stable side of a cliff


def _unstable(table: pd.DataFrame) -> bool:
    return bool((table.kind == "stability").any())


def _move(bench: Bench, model: Model, i: int, step: float) -> tuple[float, Model, pd.DataFrame, int] | None:
    """Knob `i` moved by `step`, halved while the move ignites: the step taken, the model, its
    table and the reads it cost, or None where the knob sits at its limit."""
    lo, hi = model.knobs[i].limits()
    for reads in range(1, BACKOFF + 2):
        x = model.x.copy()
        x[i] = np.clip(x[i] + step, lo, hi)
        if x[i] == model.x[i]:
            return None
        m = model.at(x)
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


def fit(bench: Bench, model: Model, start: tuple[Reading, pd.DataFrame],
        evaluations: int) -> tuple[Model, Reading, pd.DataFrame]:  # fmt: skip
    """Compass search within the limits, minimizing `loss`: each knob up then down by its step,
    halved off ignition, the first improving move taken; every step halves when none improves."""
    best, (best_r, best_t) = model, start
    best_l = loss(best_t)
    step = np.array([0.25 * (hi - lo) for lo, hi in (k.limits() for k in model.knobs)])
    floor = step / 32
    used = 0
    while used < evaluations and (step > floor).any():
        improved = False
        for i in np.flatnonzero(step > floor):
            for sign in (1, -1):
                got = _move(bench, best, i, sign * step[i])
                used += got[3] if got else 0
                if got is None or _unstable(got[2]) or loss(got[2]) >= best_l:
                    continue
                _, best, best_t, _ = got
                best_r, best_l, improved = None, loss(best_t), True
                print(f"  {model.knobs[i].name} {got[0]:+.3g}: loss {best_l:.3f}, knobs "
                      f"{np.round(best.x, 2).tolist()}", flush=True)  # fmt: skip
                break
            if used >= evaluations:
                break
        if not improved:
            step /= 2
            print(f"  no move improves; steps halve to {np.round(step, 3).tolist()}", flush=True)
    if best_r is None:
        best_r, best_t = read(bench, best)  # the winner read whole, not stopped at a failure
    return best, best_r, best_t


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
    for row in table[~table.holds & table.kind.isin(["gate", "rest", "aggregate"])].itertuples():
        print(f"   MISS {row.key}: {row.value:.3g} outside [{row.lo:g}, {row.hi:g}] ({row.source})")
    calls = table[(table.kind == "call") & ~table.holds & ~table.key.isin(reach)]
    for want in ("fires", "silent"):
        bad = calls[calls.source.str.contains(f", {want};")]
        if len(bad):
            print(f"   MISS calls that should be {want} ({len(bad)}): " + ", ".join(
                f"{k.split('.', 1)[1]} {v:.2g}" for k, v in zip(bad.key, bad.value, strict=True)))  # fmt: skip
    for row in table[(table.kind == "knob") & ~table.holds].itertuples():
        print(f"   ABSORBING {row.key}: pinned at {row.value:+.2f}, the edge of [{row.lo:g}, {row.hi:g}]")
    for note in notes:
        print(f"   {note}")
    scored = table[table.kind != "knob"]
    print(f"   holds {int(scored.holds.sum())} of {len(scored)}; required is read by `matched arm`, not here")


def diagnose(bench: Bench, model: Model, reading: tuple[Reading, pd.DataFrame] | None = None,
             notes: list[str] = ()) -> tuple[Reading, pd.DataFrame]:  # fmt: skip
    """`model` read (or its reading reused), scored and reported."""
    r, table = reading or read(bench, model)
    report(model, r, table, reachability(bench, r.rest_hz), notes)
    return r, table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="reference", choices=sorted(MODELS))
    ap.add_argument("--arm", nargs="+", help="knobless models of these `matched.spec` arms instead")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--probe", action="store_true", help="move each knob and name dead rows and conflicts")
    ap.add_argument("--fit", type=int, default=0, metavar="EVALUATIONS", help="fit the knobs, then diagnose")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    c = connectome.load()
    for model in [Model(arm, arm) for arm in a.arm] if a.arm else [MODELS[a.model]]:
        with Bench(c, model.arm, a.seeds) as bench:
            start = diagnose(bench, model)
            if a.probe and model.knobs:
                diagnose(bench, model, start, probe(bench, model, start[1]))
            if a.fit and model.knobs:
                best, *reading = fit(bench, model, start, a.fit)
                diagnose(bench, best, tuple(reading))


if __name__ == "__main__":
    main()
