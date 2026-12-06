"""Step 24's matched arms: Shiu 2024's model as his code runs it, on his graph and on MaleCNS."""

# ruff: noqa: T201 - the printed tables are the report

from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import functools
import json
import os
import pickle
import re
import time
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

# One compile thread: inductor's worker pool is a dozen processes inside core.limited's job.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
import torch  # noqa: E402 - after the compile-thread setting

from learn2fly import DATA
from learn2fly.core import connectome, gpu, lif, model_identity, parallel, session
from learn2fly.core.lif import Stimulus
from learn2fly.validation import heldout, reflexes

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

SHIU = f"{DATA}/shiu-2024"
# His model.py's default_params: mV and ms, dt Brian2's default 0.1 ms.
V0, V_RST, V_TH = -52.0, -52.0, -45.0
T_MBR, TAU, T_RFC, T_DLY, W_SYN, F_POI = 20.0, 5.0, 2.2, 1.8, 0.275, 250
DT = 0.1
RFC, DLY = round(T_RFC / DT), round(T_DLY / DT)  # 22 steps refractory, 18 of delay
# Exact update of his linear system (Brian2's `linear` method): u = v - v0, g the filtered input.
EM, EG = np.exp(-DT / T_MBR), np.exp(-DT / TAU)
CG = TAU * (EM - EG) / (T_MBR - TAU)
EDGE_CHUNK = 1 << 22  # edges per delivery pass: its gather's scratch is about 0.2 GB
# Trials side by side: the (18, trials, neurons) ring is 0.38 GB on MaleCNS, and on WDDM every
# GPU byte is also host commit.
BATCH = 32


class Graph(NamedTuple):
    """A signed count graph as his code reads it: CSR by presynaptic index, weights in mV."""

    ptr: torch.Tensor  # int64 [n+1]
    post: torch.Tensor  # int64 [m]
    w: torch.Tensor  # float32 [m], count x sign x W_SYN
    ids: np.ndarray  # one id per index: FlyWire root id or MaleCNS bodyId
    n: int


def graph(pre: np.ndarray, post: np.ndarray, signed: np.ndarray, ids: np.ndarray,
          w_syn: float = W_SYN) -> Graph:  # fmt: skip
    order = np.lexsort((post, pre))
    pre, post, signed = pre[order], post[order], signed[order]
    ptr = np.concatenate(([0], np.cumsum(np.bincount(pre, minlength=ids.size))))
    dev = "cuda"
    return Graph(torch.from_numpy(ptr).to(dev), torch.from_numpy(post.astype(np.int64)).to(dev),
                 torch.from_numpy((signed * w_syn).astype(np.float32)).to(dev), ids, ids.size)  # fmt: skip


def flywire(version: str = "630") -> Graph:
    """His published files: the completeness table orders the neurons, the connectivity signs them."""
    comp, con = ({"630": ("2023_03_23_completeness_630_final.csv", "2023_03_23_connectivity_630_final.parquet"),
                  "783": ("Completeness_783.csv", f"{DATA}/flywire-v783/Connectivity_783.parquet")}[version])  # fmt: skip
    ids = pd.read_csv(f"{SHIU}/{comp}", index_col=0).index.to_numpy(np.int64)
    d = pd.read_parquet(con if con.startswith(DATA) else f"{SHIU}/{con}")
    return graph(d.Presynaptic_Index.to_numpy(), d.Postsynaptic_Index.to_numpy(),
                 d["Excitatory x Connectivity"].to_numpy(np.float32), ids)  # fmt: skip


def malecns(c: connectome.Connectome) -> Graph:
    """His recipe on MaleCNS: the traced graph's counts, inhibitory where `nt` is GABA or glutamate."""
    inhibitory = c.neurons.nt.isin(["gaba", "glutamate"]).to_numpy()
    return graph(c.pre, c.post, np.abs(c.weight) * np.where(inhibitory[c.pre], -1.0, 1.0),
                 c.neurons.bodyId.to_numpy(np.int64))  # fmt: skip


class Trial(NamedTuple):
    """One of his trials: every stimulus a PoissonInput onto `v` at its rate, outputs silenced."""

    stimuli: tuple[Stimulus, ...]  # `lif`'s, so one list drives both models
    silenced: np.ndarray = np.empty(0, np.int64)


def simulate(g: Graph, trials: list[Trial], ms: float, seed: int,
             windows: tuple[tuple[float, float], ...] = ((0.0, 1e9),), *,
             reset_g: bool = True) -> np.ndarray:  # fmt: skip
    """Spike counts (windows, trials, neurons) of `trials` run side by side, Brian2's step order.

    Per step: integrate where not refractory, threshold, deliver the events due (written only where
    the target is not refractory, as Brian2 gates an `unless refractory` variable), Poisson kicks,
    reset `v` and, `reset_g`, `g`. `reset_g` False keeps `g` through a spike, as `lif`'s kernels do.
    A stimulus's rate is read by integer ms as `Stimulus.rate_per_step` reads it, times its scale.
    """
    if len(trials) > BATCH:
        return np.concatenate([simulate(g, trials[a : a + BATCH], ms, seed + a, windows,
                                        reset_g=reset_g)
                               for a in range(0, len(trials), BATCH)], axis=1)  # fmt: skip
    gpu.available()  # caps the allocator under core.limited: WDDM spills past VRAM into host RAM
    dev, b, n = "cuda", len(trials), g.n
    gen = torch.Generator(dev).manual_seed(seed)
    u = torch.zeros(b, n, device=dev)  # v - V0
    gs = torch.zeros(b, n, device=dev)
    last = torch.full((b, n), -(1 << 30), dtype=torch.int32, device=dev)
    target = torch.zeros(b, n, dtype=torch.bool, device=dev)  # PoissonInput targets: rfc 0
    quiet = torch.zeros(b, n, dtype=torch.bool, device=dev)
    flat, table = _drive(trials, n, ms)
    target.view(-1)[torch.from_numpy(flat).to(dev)] = True
    for k, t in enumerate(trials):
        quiet[k, torch.as_tensor(np.asarray(t.silenced, np.int64), device=dev)] = True
    flat, table = torch.from_numpy(flat).to(dev), torch.from_numpy(table).to(dev)
    # A ring of one delay's slots: a step reads its slot, then refills it with its own spikes'
    # events, which land the delay later in the same slot.
    ring = torch.zeros(DLY, b, n, device=dev)
    counts = torch.zeros(len(windows), b, n, dtype=torch.int32, device=dev)
    bounds = torch.tensor([(round(a / DT), round(z / DT)) for a, z in windows], device=dev)
    deg = g.ptr[1:] - g.ptr[:-1]
    kick = W_SYN * F_POI
    for t in range(round(ms / DT)):
        step = torch.tensor(t, dtype=torch.int32, device=dev)
        counting = (bounds[:, 0] <= step) & (bounds[:, 1] > step)
        slot = ring[t % DLY]
        u, gs, last, spk, counts = _compiled()(u, gs, last, target, slot, counts, step, counting,
                                         reset_g=reset_g)  # fmt: skip
        # A kick on a cell spiking this step lands before Brian2's reset erases it.
        hits = torch.rand(flat.numel(), generator=gen, device=dev) < table[t // round(1 / DT)]
        hits &= ~spk.view(-1)[flat]
        u.view(-1).index_add_(0, flat, hits * kick)
        slot.zero_()
        _deliver(g, spk & ~quiet, slot, deg)
    return counts.cpu().numpy()


def _drive(trials: list[Trial], n: int, ms: float) -> tuple[np.ndarray, np.ndarray]:
    """Each stimulated cell's flat (trial, neuron) index and its kick probability per step by ms."""
    flat, rows = [], []
    span = np.arange(int(np.ceil(ms)))
    for k, t in enumerate(trials):
        for s in t.stimuli:
            cells = np.asarray(s.neurons, np.int64)
            rate = np.atleast_1d(np.asarray(s.rate_hz, float))
            at = np.clip(span - round(s.t0_ms), 0, rate.size - 1)
            on = (span >= s.t0_ms) & (span < s.t1_ms)
            scale = np.ones(cells.size) if s.scale is None else np.asarray(s.scale, float)
            flat.append(k * n + cells)
            rows.append(np.where(on, rate[at], 0.0)[:, None] * scale[None, :])
    if not flat:
        return np.empty(0, np.int64), np.zeros((span.size, 0), np.float32)
    return np.concatenate(flat), (np.concatenate(rows, 1) * DT / 1000).astype(np.float32)


def _step_eager(u, gs, last, target, inc, counts, step, counting, *, reset_g):  # noqa: ANN001, ANN202, PLR0913
    """One step fused: integrate where free, threshold, the due events where free, reset."""
    free = ((step - last) >= RFC) | target
    un = torch.where(free, u * EM + gs * CG, u)
    gn = torch.where(free, gs * EG + inc, gs)
    spk = (un > V_TH - V0) & free
    return (torch.where(spk, V_RST - V0, un), torch.where(spk, 0.0, gn) if reset_g else gn,
            torch.where(spk, step, last), spk, counts + (spk[None] & counting[:, None, None]))  # fmt: skip


@functools.cache
def _compiled():  # compiled on first use: importing inductor costs a second
    return torch.compile(_step_eager, dynamic=False)


def rates(g: Graph, conditions: dict[str, Trial], runs: int = 30, ms: float = 1000.0,
          seed: int = 0, window: tuple[float, float] | None = None) -> pd.DataFrame:  # fmt: skip
    """His `get_rate`: Hz per neuron per condition over `runs` trials, rows the conditions."""
    a, z = window or (0.0, ms)
    jobs = [k for k in range(len(conditions)) for _ in range(runs)]
    trials = list(conditions.values())
    out = np.zeros((len(conditions), g.n))
    for start in range(0, len(jobs), BATCH):
        chunk = jobs[start : start + BATCH]
        counts = simulate(g, [trials[k] for k in chunk], ms, seed + start, ((a, z),))[0]
        np.add.at(out, chunk, counts)
    return pd.DataFrame(out / runs / ((z - a) / 1000), index=list(conditions))


def _deliver(g: Graph, spikes: torch.Tensor, slot: torch.Tensor, deg: torch.Tensor) -> None:
    """One step's spikes (trials, neurons): every out-edge's weight into `slot`, chunk by chunk."""
    n = spikes.shape[1]
    nz = spikes.nonzero()
    if not nz.numel():
        return
    pre = nz[:, 1]
    counts = deg[pre]
    ends = torch.cumsum(counts, 0)
    total = int(ends[-1])
    flat = slot.view(-1)
    for a in range(0, total, EDGE_CHUNK):
        pos = torch.arange(a, min(total, a + EDGE_CHUNK), device=nz.device)
        row = torch.searchsorted(ends, pos, right=True)
        e = g.ptr[pre[row]] + pos - (ends[row] - counts[row])
        flat.index_add_(0, nz[row, 0] * n + g.post[e], g.w[e])


def heldout_score(g: Graph, c: connectome.Connectome, seeds: int, *,
                  reset_g: bool = True) -> list[pd.DataFrame]:  # fmt: skip
    """`heldout.score`'s conditions, populations and windows under his model, one trial per seed."""
    # His activation is a Poisson kick onto v, so the driven types and the forced GRNs alike are
    # PoissonInput targets; a silenced type keeps firing and delivers nothing.
    sugar = c.select(reflexes.SUGAR)
    plan, trials = [], {}
    for hz in (20, 100):
        trials[f"control {hz}"] = (Trial((Stimulus(sugar, hz, 200, 800),)), 1000)
    for row in heldout.load().itertuples():
        types = c.select(list(row.types))
        if row.assay in ("screen", "grooming"):
            drive = Stimulus(types, heldout.DRIVE_HZ[row.assay], 100, 600)
            trials[row.condition] = (Trial((drive,)), 600)
            plan.append((row, None, None))
        elif row.assay == "required":
            trials[row.condition] = (Trial((Stimulus(sugar, 100, 200, 800),), types), 1000)
            plan.append((row, "control 100", heldout.REQUIRED_BELOW))
        else:
            hz = 20 if "20 Hz" in row.condition else 100
            drive = Stimulus(types, heldout.DRIVE_HZ["ir94e"], 200, 800)
            trials[row.condition] = (Trial((Stimulus(sugar, hz, 200, 800), drive)), 1000)
            plan.append((row, f"control {hz}", heldout.HALVED_BELOW))
    counts = {}
    for ms in (600, 1000):
        names = [k for k, (_, d) in trials.items() if d == ms]
        window = (100, 600) if ms == 600 else (250, 800)
        jobs = [(k, s) for s in range(seeds) for k in names]
        got = simulate(g, [trials[k][0] for k, _ in jobs], ms, ms, (window,))[0]
        counts |= {job: row for job, row in zip(jobs, got, strict=True)}
    out = []
    for s in range(seeds):
        rows = []
        for row, ref, below in plan:
            readout = c.select(list(row.readout))
            hz = counts[row.condition, s][readout].mean() / (0.5 if ref is None else 0.55)
            if ref is None:
                value, predicted = hz, hz > 0
            else:
                base = counts[ref, s][readout].mean() / 0.55 or np.nan
                value = hz / base
                predicted = value <= below
            rows.append((row.assay, row.condition, row.expected, bool(predicted), float(value)))
        out.append(pd.DataFrame(rows, columns=["assay", "condition", "expected", "predicted", "value"]))
    return out


def his_score(g: Graph, c: connectome.Connectome, side: str | None = "L", runs: int = 30,
              sugar_hz: float = 50.0) -> pd.DataFrame:  # fmt: skip
    """The held-out set under his protocol: 1 s driven throughout, `runs` trials, rates over the
    trial; sugar from one side's LB3 (`side`, both when None) as his 21 GRNs are one side's, and
    his required assay at 50 Hz sugar (Supp Table 2 col 6). Value columns name each MN9."""
    lb3 = c.select(reflexes.SUGAR)
    sugar = lb3 if side is None else lb3[(c.neurons.rootSide.iloc[lb3] == side).to_numpy()]
    rows = heldout.load()
    def on(cells: np.ndarray, hz: float) -> Stimulus:
        return Stimulus(cells, hz, 0, 1000)

    cond = {"control": Trial((on(sugar, sugar_hz),))}
    cond |= {f"control {hz}": Trial((on(sugar, hz),)) for hz in (20, 100)}
    for row in rows.itertuples():
        types = c.select(list(row.types))
        if row.assay in ("screen", "grooming"):
            cond[row.condition] = Trial((on(types, heldout.DRIVE_HZ[row.assay]),))
        elif row.assay == "required":
            cond[row.condition] = Trial((on(sugar, sugar_hz),), types)
        else:
            hz = 20 if "20 Hz" in row.condition else 100
            cond[row.condition] = Trial((on(sugar, hz), on(types, heldout.DRIVE_HZ["ir94e"])))
    hz = rates(g, cond, runs)
    out = []
    for row in rows.itertuples():
        readout = c.select(list(row.readout))
        got = hz.loc[row.condition].to_numpy()[readout]
        if row.assay in ("screen", "grooming"):
            ratio = got
            predicted = bool((got > 0).any())
        else:
            ref = "control" if row.assay == "required" else f"control {20 if '20 Hz' in row.condition else 100}"
            base = hz.loc[ref].to_numpy()[readout]
            ratio = np.divide(got, base, out=np.full(got.shape, np.nan), where=base > 0)
            below = heldout.REQUIRED_BELOW if row.assay == "required" else heldout.HALVED_BELOW
            predicted = bool(got.mean() <= below * base.mean()) if base.mean() > 0 else False
        out.append((row.assay, row.condition, row.expected, predicted, *np.resize(ratio, 2)))
    return pd.DataFrame(out, columns=["assay", "condition", "expected", "predicted", "v0", "v1"])


# The gate rows whose comparison is Shiu's, read off his model.
SHIU_GATE = ("rest_net_hz", "sugar_mn9", "sugar_net_hz", "sugar_gf", "bitter_margin", "bitter_mn9",
             "weak_mn9", "dose_margin", "loom_mn9", "quiet_return_hz", "quiet_mn9")  # fmt: skip


def gate_score(g: Graph, c: connectome.Connectome, seeds: int) -> list[dict[str, float]]:
    """`reflexes.numbers`' taste and loom specificity values under his model, one dict per seed."""
    # `reflexes.trials`' own stimuli, the loom's at the reference's encoder rates (the boundary).
    trials = [reflexes.trials(c, reflexes.PARAMS, s) for s in range(seeds)]
    mn9, gf = c.select(reflexes.MN9), c.select(reflexes.GF)
    unforced = np.flatnonzero(~lif.terminals(c))
    windows = ((0, 500), (250, 800), (0, 1000), (0, reflexes.LOOM_MS), (1700, 2000))
    hz = {}
    for k in range(reflexes.TRIALS - 1):  # the odour trial reads only the antennal lobe
        ms = trials[0][k].duration_ms
        got = simulate(g, [Trial(tuple(t[k].stimuli)) for t in trials], ms, 24 + k, windows)
        hz[k] = [[(got[w, s] / ((z - a) / 1000)) for w, (a, z) in enumerate(windows)]
                 for s in range(seeds)]  # fmt: skip
    out = []
    for s in range(seeds):
        rest, sugar, both, bitter, weak, loom, quiet = (hz[k][s] for k in range(7))
        sugar_mn9, weak_mn9 = sugar[1][mn9].mean(), weak[1][mn9].mean()
        rest_net = rest[0][unforced].mean()
        out.append({
            "rest_net_hz": rest_net, "sugar_mn9": sugar_mn9, "sugar_net_hz": sugar[2][unforced].mean(),
            "sugar_gf": sugar[1][gf].mean(), "bitter_margin": 0.5 * sugar_mn9 - both[1][mn9].mean(),
            "bitter_mn9": bitter[1][mn9].mean(), "weak_mn9": weak_mn9,
            "dose_margin": 0.9 * sugar_mn9 - weak_mn9, "loom_mn9": loom[3][mn9].mean(),
            "loom_net_hz": loom[3][unforced].mean(),
            "quiet_return_hz": quiet[4][unforced].mean() - rest_net, "quiet_mn9": quiet[4][mn9].mean(),
        })  # fmt: skip
    return out


# ---- his recipe in this kernel, and the reference's features added one at a time ----
# Shiu and the reference share one per-synapse drive, R G_SYN gain (E_E - rest), at 4,589 input
# synapses: his 0.275 mV everywhere, the reference's 1,262 / N mV. An arm keeps that anchor, so
# no gain is tuned: the features are the synapse's form, the threshold and how drive scales.
G_REF = lif.NETWORK_GAIN  # the reference's gain, reflexes.PARAMS
REF_DRIVE = lif.E_E - lif.Params.v_rest  # 52 mV, the reference's excitatory driving force at rest
ANCHOR_N = lif.R_X_N * lif.G_SYN * G_REF * REF_DRIVE / W_SYN  # 4,588 synapses
DELTA = 1e5  # mV from the rest to both reversals: his current synapse as the conductance limit
REF_FEATURES = ("signs", "terminals", "spontaneous", "conductance", "threshold", "size", "families",
                "routes", "graded", "depression", "gap", "dendritic", "facilitation", "gpcr",
                "rebound", "noise", "delay", "gabab", "muscarinic", "exc_glu",
                "cotx", "calcium", "vchannels", "receptors", "desens", "stochastic",
                "glial_uptake", "glial_mod", "ions", "temp", "energy", "homeostasis",
                "attention")  # fmt: skip
EXTRA_FEATURES = ("uncalled", "sex")
FEATURES = (*REF_FEATURES, *EXTRA_FEATURES)
TABLES = ("FAMILIES", "IN_VIVO", "SPONTANEOUS", "DEPRESSION", "GS", "TAU_S", "TAU_I", "GRADED",
          "GRADED_V0", "R_IN", "ROUTES", "E_I_FAMILY", "PRESYNAPTIC", "GAP", "R_AX", "GPCR",
          "GPCR_HALF", "FACILITATION", "IH", "NOISE", "CONDUCTION_DELAY",
          "CO_TRANSMISSION", "INTRACELLULAR_CA", "CA_CHANNELS", "V_CHANNELS", "RECEPTOR_KINETICS",
          "DESENSITIZATION", "STOCHASTIC_RELEASE", "GLIAL_UPTAKE", "GLIAL_MODULATION",
          "GLIAL_ROUTES", "ION_HOMEOSTASIS", "ENERGY_BUDGET", "HOMEOSTASIS", "ATTENTION")  # fmt: skip
GROUPS = {  # the lif tables each feature restores
    "spontaneous": ("SPONTANEOUS",),
    "families": ("FAMILIES", "IN_VIVO", "R_IN", "E_I_FAMILY", "TAU_S", "GS"),
    "routes": ("ROUTES",),
    "graded": ("GRADED", "GRADED_V0"),
    "depression": ("DEPRESSION", "PRESYNAPTIC"),
    "gap": ("GAP",),
    "dendritic": ("R_AX",),
    "facilitation": ("FACILITATION",),
    "gpcr": ("GPCR", "GPCR_HALF"),
    "rebound": ("IH",),
    "noise": ("NOISE",),
    "delay": ("CONDUCTION_DELAY",),
    "cotx": ("CO_TRANSMISSION",),
    "calcium": ("INTRACELLULAR_CA", "CA_CHANNELS"),
    "vchannels": ("V_CHANNELS",),
    "receptors": ("RECEPTOR_KINETICS",),
    "desens": ("DESENSITIZATION",),
    "stochastic": ("STOCHASTIC_RELEASE",),
    "glial_uptake": ("GLIAL_UPTAKE",),
    "glial_mod": ("GLIAL_MODULATION", "GLIAL_ROUTES"),
    "ions": ("ION_HOMEOSTASIS",),
    "energy": ("ENERGY_BUDGET",),
    "homeostasis": ("HOMEOSTASIS",),
    "attention": ("ATTENTION",),
}


@contextlib.contextmanager
def arm(c: connectome.Connectome, features: frozenset[str]) -> Iterator[tuple[connectome.Connectome, lif.Params]]:
    """His recipe in `lif`'s kernel with `features` of the reference's restored: the graph, Params."""
    from learn2fly import model as model_file  # noqa: PLC0415 - read optional route tables

    kept = {k: getattr(lif, k) for k in (*TABLES, "E_I", "THRESHOLD_ABOVE_REST", "TEMPERATURE_C")}
    rows = lif._spontaneous_rows  # noqa: SLF001 - the per-type table SPONTANEOUS reads beside it
    restore = {t for f in features & set(GROUPS) for t in GROUPS[f]}
    for k in TABLES:
        if k not in restore:
            setattr(lif, k, set() if isinstance(kept[k], set) else {})
    if "temp" not in features:
        lif.TEMPERATURE_C = lif.T_REF_C
    if "routes" in features:
        merged = {}
        if "gabab" in features:
            merged |= getattr(model_file, "GABA_B_ROUTES", {})
        merged |= lif.ROUTES
        if "muscarinic" in features:
            merged |= getattr(model_file, "MUSCARINIC_ROUTES", {})
        if "exc_glu" in features:
            merged |= getattr(model_file, "EXCITATORY_GLUTAMATE_ROUTES", {})
        lif.ROUTES = merged
    if "spontaneous" not in features:
        lif._spontaneous_rows = {}  # noqa: SLF001
    rest = lif.Params.v_rest
    if "conductance" not in features:  # every voltage moved DELTA - 52 mV down, reversals apart
        shift = -DELTA - rest
        lif.FAMILIES = {k: tuple(x if x is None or i == 3 else x + shift for i, x in enumerate(row))
                        for k, row in lif.FAMILIES.items()}  # fmt: skip
        lif.E_I, lif.E_I_FAMILY, rest = -2 * DELTA, {}, -DELTA
    gain = G_REF * REF_DRIVE / (lif.E_E - rest)  # the anchor's drive under either form
    # The reference's N, or one resistance R_X_N / ANCHOR_N; R_IN's recordings ride on "families".
    size = c.in_synapses if "size" in features else np.full(c.n, ANCHOR_N)
    if "threshold" not in features:  # his 7 mV, for a family row without a threshold as well
        lif.THRESHOLD_ABOVE_REST = V_TH - V0
    p = lif.Params(gain=gain, v_rest=rest, v_th=rest + lif.THRESHOLD_ABOVE_REST, v_reset=rest)
    try:
        g = _arm_graph(c, size, signs="signs" in features, terminals="terminals" in features)
        if "uncalled" in features:
            g = connectome.infer_uncalled_nt(g, update_modulatory="signs" in features)
        yield g, p
    finally:
        for k, v in kept.items():
            setattr(lif, k, v)
        lif._spontaneous_rows = rows  # noqa: SLF001


def _arm_graph(c: connectome.Connectome, size: np.ndarray, *, signs: bool,
               terminals: bool) -> connectome.Connectome:  # fmt: skip
    """`c` with his signs (GABA and glutamate inhibit, every other cell excites, none modulates)
    unless `signs`, sensory cells ordinary unless `terminals`, and `size` as the resistance's N."""
    if signs and terminals and size is c.in_synapses:
        return c
    neurons = c.neurons
    if not terminals:
        neurons = neurons.assign(superclass=neurons.superclass.str.replace("sensory", "afferent"))
    if signs:
        return connectome.Connectome(c.ptr, c.post, c.weight, neurons, size)
    inhibitory = c.neurons.nt.isin(["gaba", "glutamate"]).to_numpy()
    weight = (np.abs(c.weight) * np.where(inhibitory[c.pre], -1, 1)).astype(np.float32)
    return connectome.Connectome(c.ptr, c.post, weight, neurons, size, np.zeros(c.n, bool))


# ---- arm specs: "ref" or "his", then +feature / -feature, then @th= @inh= @alpha= @adapt= ----
LAUNCH_RUNS = 20  # runs a branch launch holds: the kernel's cost per brain is least at 18 to 26
ARM_CAP = 2_000_000  # records per run: an ignited run censors here instead of filling host RAM
ARM_BATCH = 8  # runs per launch: an ignited launch's spike download scales with it


@dataclasses.dataclass(frozen=True)
class Adapted(connectome.Connectome):
    """A graph whose slow route is given per edge, so `silenced` (a `replace`) keeps it."""

    w_slow: np.ndarray = dataclasses.field(default=None, repr=False)


SCOPE = os.path.join(os.path.dirname(__file__), "stabilizer_scope.json")  # the feeding stabilizer's cells


def adapted(c: connectome.Connectome, p: lif.Params, a: float, cells: np.ndarray | None = None) -> Adapted:
    """Every unforced, unmodulatory cell, or `cells`, gets an autapse on the slow K+ route (gb, E_K,
    TAU_GB): a spike adds R x dg = a, an afterhyperpolarization near a (v - E_K) decaying over the
    route's tau, at `p`'s inhibitory scale."""
    fast, slow = lif.routed(c)
    if cells is None:
        cells = np.flatnonzero(~lif.terminals(c) & ~c.modulatory)
    w = -a / lif.resistance(c)[cells] / (p.gain * lif.G_SYN * p.inh_ratio)
    pre = np.r_[c.pre, cells]
    order = np.argsort(pre, kind="stable")
    ptr = np.r_[0, np.cumsum(np.bincount(pre, minlength=c.n))].astype(np.int64)
    return Adapted(ptr, np.r_[c.post, cells][order].astype(np.int32),
                   np.r_[fast, np.zeros(cells.size)][order].astype(np.float32), c.neurons,
                   c.in_synapses, c.modulatory, w_slow=np.r_[slow, w][order].astype(np.float32))  # fmt: skip


def axonal(c: connectome.Connectome, signs: str) -> connectome.Connectome:
    """`c` with axonal-compartment inputs attenuated to dendritic counts and weights: each contact
    onto an ALPN scaled by its antennal-lobe share (and its `in_synapses` set to AL dendritic
    inputs), and FB tangential (`FB\\d*`) inputs onto `PFN*` axon terminals zeroed and removed from
    PFN `in_synapses`; a declared point-neuron approximation, not a multi-compartment model."""
    from learn2fly.build import build_pn_roi  # noqa: PLC0415 - read only by this option

    roi = pd.read_parquet(build_pn_roi.OUT)
    row = pd.Series(np.arange(c.n), index=c.neurons.bodyId.to_numpy())
    roi = roi.assign(pre=row.reindex(roi.body_pre).to_numpy(), post=row.reindex(roi.body_post).to_numpy()).dropna()
    by = roi.assign(al=roi.primary_post.str.startswith("AL") * roi.n).groupby(["pre", "post"])[["al", "n"]].sum()
    share = (by.al / by.n).reindex(pd.MultiIndex.from_arrays([c.pre.astype(np.int64), c.post.astype(np.int64)])).to_numpy()
    scaled = ~np.isnan(share) & ((c.weight < 0) if signs == "inh" else True)
    weight = np.where(scaled, c.weight * np.nan_to_num(share, nan=1.0), c.weight).astype(np.float32)
    in_syn = c.in_synapses.astype(np.float64, copy=True)
    if signs == "both":
        alpn = lif.family(c, ("class", "ALPN"))
        al_in = np.bincount(c.post, weights=np.where(~np.isnan(share), np.abs(weight), 0.0), minlength=c.n)
        in_syn[alpn] = np.maximum(al_in[alpn], 1.0)
        types = c.neurons.type.fillna("").astype(str)
        fb_to_pfn = types.str.match(r"^FB\d").to_numpy()[c.pre] & types.str.startswith("PFN").to_numpy()[c.post]
        fb_in = np.bincount(c.post[fb_to_pfn], weights=np.abs(weight[fb_to_pfn]), minlength=c.n)
        is_pfn = types.str.startswith("PFN").to_numpy()
        in_syn[is_pfn] = np.maximum(in_syn[is_pfn] - fb_in[is_pfn], 1.0)
        weight = np.where(fb_to_pfn, np.float32(0.0), weight)
    return connectome.Connectome(c.ptr, c.post, weight, c.neurons, in_syn.astype(c.in_synapses.dtype), c.modulatory)


def proximity(c: connectome.Connectome, lambda_um: float) -> connectome.Connectome:
    """Scale synapses onto key feeding/motor neurons by MaleCNS 3D electrotonic proximity
    `clip(exp(-d_rel_um / lambda_um), 0.5, 2.0)` (`build_geometry`)."""
    from learn2fly.build import build_geometry  # noqa: PLC0415 - read only by this option

    geo = pd.read_parquet(build_geometry.OUT)
    row = pd.Series(np.arange(c.n), index=c.neurons.bodyId.to_numpy())
    pre = row.reindex(geo.body_pre).to_numpy()
    post = row.reindex(geo.body_post).to_numpy()
    ok = ~np.isnan(pre) & ~np.isnan(post)
    pre, post, drel = pre[ok].astype(np.int64), post[ok].astype(np.int64), geo.d_rel_um.to_numpy()[ok]
    att = pd.Series(np.clip(np.exp(-drel / lambda_um), 0.5, 2.0), index=pd.MultiIndex.from_arrays([pre, post]))
    fac = att.reindex(pd.MultiIndex.from_arrays([c.pre.astype(np.int64), c.post.astype(np.int64)])).to_numpy()
    weight = np.where(~np.isnan(fac), c.weight * np.nan_to_num(fac, nan=1.0), c.weight).astype(np.float32)
    return connectome.Connectome(c.ptr, c.post, weight, c.neurons, c.in_synapses, c.modulatory)


def premotor_core(g: connectome.Connectome) -> np.ndarray:
    """MN9's excitatory premotor cells: 20 or more resolved synapses onto MN9, as `solver.feeding`
    selects them."""
    fast = np.where(g.modulatory[g.pre], 0.0, lif.routed(g)[0])
    mn9 = g.select(reflexes.MN9)
    return np.flatnonzero(np.bincount(g.pre, weights=np.where(np.isin(g.post, mn9), fast, 0.0), minlength=g.n) >= 20)


def mn9_output(g: connectome.Connectome, scale: float) -> connectome.Connectome:
    """`g` with MN9's excitatory premotor cells' edges onto MN9 scaled by `scale` and read through
    each sender's second resource (`Connectome.edge_x` -2), whose kinetics `solver`'s recovery2 knob
    sets; every other edge on the sender's own resource. Applied last: later rebuilds drop edge_x."""
    sel = np.isin(g.pre, premotor_core(g)) & np.isin(g.post, g.select(reflexes.MN9))
    ex = np.where(sel, -2.0, -1.0).astype(np.float32)
    return dataclasses.replace(g, weight=np.where(sel, g.weight * scale, g.weight).astype(np.float32), edge_x=ex)


def premotor(g: connectome.Connectome, factor: float, *, inhibition: bool = False,
             nt: str | None = None) -> connectome.Connectome:  # fmt: skip
    """`g` with the excitatory edges among MN9's excitatory premotor cells scaled by `factor`, or
    with `inhibition` every inhibitory edge onto them, from senders of transmitter `nt` if given.
    Other edges and input counts stay."""
    core = premotor_core(g)
    onto = np.isin(g.post, core)
    inner = (onto & (g.weight < 0)) if inhibition else (np.isin(g.pre, core) & onto & (g.weight > 0))
    if nt is not None:
        inner &= (g.neurons.nt.astype(str).to_numpy() == nt)[g.pre]
    weight = np.where(inner, g.weight * factor, g.weight).astype(np.float32)
    return connectome.Connectome(g.ptr, g.post, weight, g.neurons, g.in_synapses, g.modulatory)


def presynaptic_sweet(k: float, tau: float) -> None:
    """GABA onto the sweet receptor terminals (LB3) on the slow route at `k` times its weight, its
    conductance decaying in `tau` ms and dividing release, as the ORN terminal's (lif.PRESYNAPTIC).
    Chu 2014 supports the receptor; k and tau are declared assumptions. Sets lif's ROUTES,
    PRESYNAPTIC and GABA_B rows, which `arm` restores."""
    sweet = [("type", t) for t in reflexes.SUGAR]
    lif.ROUTES = {**lif.ROUTES, **{(("nt", "gaba"), s): (0.0, k) for s in sweet}}
    lif.PRESYNAPTIC = {**lif.PRESYNAPTIC, **dict.fromkeys(sweet, 1.0)}
    lif.GABA_B = {**lif.GABA_B, **dict.fromkeys(sweet, tau)}


RELAY_SHARE = 0.2  # a first gustatory relay takes this share of its input synapses from receptors


def relayed(g: connectome.Connectome, p: lif.Params, tau: float) -> connectome.Connectome:
    """`g` whose first gustatory relays integrate excitation with decay `tau` ms at equal area
    per event: their excitatory weights scaled by p.tau_s / tau, their inhibition's decay kept.
    Sets lif's TAU_S and TAU_I rows, which `arm` restores."""
    n = g.neurons
    gus = (n["class"].astype(str) == "gustatory").to_numpy()
    out = g.out_edges(np.flatnonzero(gus))
    share = np.bincount(g.post[out], weights=np.abs(g.weight[out]).astype(float), minlength=g.n)
    relay = (share >= RELAY_SHARE * np.maximum(g.in_synapses, 1)) & ~gus
    lif.TAU_S = {**lif.TAU_S, ("gustatory_relay", True): tau}
    lif.TAU_I = {**lif.TAU_I, ("gustatory_relay", True): p.tau_s}
    weight = np.where(relay[g.post] & (g.weight > 0), g.weight * p.tau_s / tau, g.weight).astype(np.float32)
    return connectome.Connectome(g.ptr, g.post, weight, n.assign(gustatory_relay=relay), g.in_synapses,
                                 g.modulatory)  # fmt: skip


AGE_REF_DAYS = 5.0  # young-adult reference age (days post-eclosion); neutral identity
ARBOR_AMP = 0.35  # s-LNv circadian terminal remodeling amplitude (ZT2 peak 1.35x, ZT14 trough 0.65x; Fernandez 2008)
_MEDULLA_RE = r"^(?:Dm|Mi|Tm|TmY|Pm|Mt|C[23]|Lawf)"
_FRU_TYPE_RE = r"^(?:mAL|pC1|pC2|P1|aIPg|vPR|aSP)"


def _lognormal_scale(rng: np.random.Generator, size: int, cv: float,
                     dtype: type = np.float32) -> np.ndarray:  # fmt: skip
    """Strictly positive log-normal multiplier with exact mean 1 and coefficient of variation `cv`."""
    sigma = float(np.sqrt(np.log1p(cv * cv)))
    mu = -0.5 * sigma * sigma
    z = rng.standard_normal(size, dtype=dtype)
    return np.exp(dtype(mu) + dtype(sigma) * z)


def sex_dimorphism(g: connectome.Connectome, sex: str = "female") -> connectome.Connectome:
    """Principled `fruitless`/`dsx` sexually dimorphic transform of the MaleCNS connectome
    (Cachero 2010, Kimura 2008): `"male"` is the native MaleCNS identity; `"female"` silences
    male-specific (`dimorphism == "male-specific"` and central `.*\\d+m`) outputs and scales
    dimorphic `fru`/`dsx` courtship (0.5x) and SEZ/gustatory (0.75x) projections."""
    mode = sex.strip().lower()
    if mode == "male":
        return g
    if mode != "female":
        msg = f"sex must be 'male' or 'female', got {sex!r}"
        raise ValueError(msg)
    n = g.neurons
    meta = connectome.malecns_metadata(n, ("dimorphism", "fruDsx"))
    types = n.type.fillna("").astype(str)
    dim = meta["dimorphism"].fillna("").astype(str)
    fru = meta["fruDsx"].notna().to_numpy()
    central_m = types.str.fullmatch(r".*\d+m").to_numpy() & ~types.str.match(r"^(?:ORN_|ER\d)").to_numpy()
    male_spec = dim.isin(["male-specific", "potentially male-specific"]).to_numpy() | central_m
    fru_dim = (~male_spec) & (
        fru | dim.isin(["sexually dimorphic", "potentially sexually dimorphic"]).to_numpy()
        | types.str.match(_FRU_TYPE_RE).to_numpy()
    )
    cls = n["class"].fillna("").astype(str) if "class" in n else pd.Series("", index=n.index)
    sez = (types.str.startswith(("GNG", "SEZ")) | cls.isin(["gustatory", "SEZPN"])).to_numpy()

    pre, post = g.pre, g.post
    scale = np.ones(g.weight.size, np.float32)
    scale[male_spec[pre]] = np.float32(0.0)
    scale[fru_dim[pre] & fru_dim[post]] = np.float32(0.5)
    scale[fru_dim[pre] & sez[post] & ~fru_dim[post]] = np.float32(0.75)
    weight = (g.weight * scale).astype(np.float32)
    return dataclasses.replace(g, weight=weight)


def individual_variability(g: connectome.Connectome, cv: float, seed: int = 0) -> connectome.Connectome:
    """Deterministic biological connectome variability (Linneweber 2020): log-normal scaling of
    edge weights and cellular input resistance (`in_synapses`) with declared `cv` and `seed`.
    Exact identity at `cv == 0`."""
    if cv < 0:
        msg = f"individual variability cv must be nonnegative, got {cv}"
        raise ValueError(msg)
    if cv == 0.0:
        return g
    rng = np.random.default_rng(int(seed))
    w_scale = _lognormal_scale(rng, g.weight.size, float(cv), np.float32)
    r_scale = _lognormal_scale(rng, g.n, float(cv), np.float64)
    weight = (g.weight * w_scale).astype(np.float32)
    in_syn = np.maximum(g.in_synapses / r_scale, 1.0).astype(g.in_synapses.dtype)
    return dataclasses.replace(g, weight=weight, in_synapses=in_syn)


def aging(g: connectome.Connectome, days: float) -> connectome.Connectome:
    """Age-dependent synaptic efficacy, input-resistance leak, and long-tract conduction slowing
    (Tamura 2003, Iliadi 2012, Gupta 2013): neutral identity at young-adult reference `days <= 5.0`,
    gradual physiological decline across 30-60 days."""
    if days < 0:
        msg = f"age in days must be nonnegative, got {days}"
        raise ValueError(msg)
    if days <= AGE_REF_DAYS:
        return g
    delta = float(days) - AGE_REF_DAYS
    w_base = float(1.0 - 0.25 * (1.0 - np.exp(-delta / 45.0)))
    w_mb = float(1.0 - 0.20 * (1.0 - np.exp(-delta / 35.0)))
    r_loss = float(1.0 + 0.20 * (1.0 - np.exp(-delta / 50.0)))
    n = g.neurons
    cls = n["class"].fillna("").astype(str) if "class" in n else pd.Series("", index=n.index)
    is_mb = cls.isin(["Kenyon_Cell", "MBON", "DAN"]).to_numpy()
    sender_scale = np.where(is_mb, w_base * w_mb, w_base).astype(np.float32)
    weight = (g.weight * sender_scale[g.pre]).astype(np.float32)
    in_syn = (g.in_synapses * r_loss).astype(g.in_synapses.dtype)
    neurons = n
    if delta >= 25.0 and "superclass" in n:  # long brain<->VNC tract conduction slows at >=30 days
        extra_blk = 2 if delta >= 45.0 else 1
        long_tract = n.superclass.isin(["descending_neuron", "ascending_neuron"]).to_numpy()
        base_blk = lif.delay_blocks(g).astype(np.float64)
        slowed = np.minimum(base_blk + extra_blk, lif.LONG_SLOTS - 1)
        neurons = n.assign(delay_blk=np.where(long_tract & (base_blk > 1), slowed, base_blk))
    return dataclasses.replace(g, weight=weight, in_synapses=in_syn, neurons=neurons)


def structural_turnover(g: connectome.Connectome, state: float, seed: int = 0) -> connectome.Connectome:
    """Wake/sleep synaptic homeostatic scaling (Bushey 2011: `state > 0` wake upscaling, `state < 0`
    sleep downscaling) plus slow structural synapse formation/retraction turnover (Baltruschat 2021
    MB calyx, Devaud 2001 AL glomeruli). Exact identity at `state == 0.0`."""
    if state == 0.0:
        return g
    s = float(np.clip(state, -1.5, 1.5))
    mag = abs(s)
    global_scale = np.float32(1.0 + 0.20 * s)
    rng = np.random.default_rng(int(seed))
    n = g.neurons
    cls = n["class"].fillna("").astype(str) if "class" in n else pd.Series("", index=n.index)
    plastic = cls.isin(["Kenyon_Cell", "MBON", "ALPN", "ALLN"]).to_numpy()
    is_plastic = plastic[g.pre] | plastic[g.post]
    sigma = np.where(is_plastic, 0.12 * mag, 0.03 * mag).astype(np.float32)
    z = rng.standard_normal(g.weight.size, dtype=np.float32)
    remodel = np.exp(-0.5 * sigma * sigma + sigma * z) * global_scale
    p_retract = np.float32((0.05 if s < 0 else 0.02) * min(mag, 1.0))
    weak = np.abs(g.weight) <= 2.0
    retracted = weak & (rng.random(g.weight.size, dtype=np.float32) < p_retract)
    weight = np.where(retracted, np.float32(0.0), g.weight * remodel).astype(np.float32)
    return dataclasses.replace(g, weight=weight)


def daily_arbor(g: connectome.Connectome, zt_hours: float | None) -> connectome.Connectome:
    """Circadian `s-LNv` dorsal terminal expansion/retraction (Fernandez 2008): sinusoidal scaling
    of `s-LNv` outgoing weights with peak at ZT2 (1 + ARBOR_AMP), trough at ZT14 (1 - ARBOR_AMP),
    and exact neutral identity at ZT8, ZT20, or None."""
    if zt_hours is None:
        return g
    phase = float(np.cos(2.0 * np.pi * (float(zt_hours) - 2.0) / 24.0))
    if abs(phase) < 1e-12:
        return g
    slnv = g.select(["s-LNv"])
    if not slnv.size:
        return g
    edges = g.out_edges(slnv)
    if not edges.size:
        return g
    weight = g.weight.copy()
    weight[edges] = (weight[edges] * np.float32(1.0 + ARBOR_AMP * phase)).astype(np.float32)
    return dataclasses.replace(g, weight=weight)


def neurogenesis(g: connectome.Connectome, injury_rate: float) -> connectome.Connectome:
    """Low-rate adult medulla (Fernandez-Hernandez 2013) and injury-induced central brain
    (Crocker 2021) neurogenesis reserve: recruits outgoing reserve plasticity scaling in medulla
    and central-brain intrinsic territories proportional to `injury_rate`. Exact identity at 0."""
    if injury_rate < 0:
        msg = f"neurogenesis injury_rate must be nonnegative, got {injury_rate}"
        raise ValueError(msg)
    if injury_rate == 0.0:
        return g
    rate = float(np.clip(injury_rate, 0.0, 2.0))
    n = g.neurons
    sc = n.superclass.fillna("").astype(str) if "superclass" in n else pd.Series("", index=n.index)
    types = n.type.fillna("").astype(str)
    medulla = ((sc == "ol_intrinsic") & types.str.match(_MEDULLA_RE)).to_numpy()
    central = (sc == "cb_intrinsic").to_numpy()
    sender_scale = np.ones(g.n, np.float32)
    sender_scale[medulla] = np.float32(1.0 + 0.15 * rate)
    sender_scale[central] = np.float32(1.0 + 0.08 * rate)
    weight = (g.weight * sender_scale[g.pre]).astype(np.float32)
    return dataclasses.replace(g, weight=weight)


@contextlib.contextmanager
def spec(c: connectome.Connectome, text: str) -> Iterator[tuple[connectome.Connectome, lif.Params]]:
    """An arm by name: "ref-size@th=13" is the reference without its size rule at 13 mV above
    rest, "his+threshold" his recipe with the reference's threshold. @inh sets `inh_ratio`, @alpha
    R = R_X_N / (N^alpha ANCHOR_N^(1-alpha)), @adapt `adapted`'s a, @excite=T1+T2 lets those
    modulatory types transmit as fast synapses at their sign, @premotor=F scales the excitation among
    MN9's excitatory premotor cells and @coreinh=F the inhibition onto them (@coreglu=F its
    glutamatergic part), @spont=REGEX:HZ sets matching gustatory types' spontaneous rate,
    @relay=TAU slows the first gustatory relays' excitation at equal area, @presyn=K:TAU adds GABA-B
    presynaptic inhibition to the sweet terminals, @axon=inh (or both) scales each such
    contact onto a PN by its antennal-lobe share (`build_pn_roi`), the point neuron's stand-in for
    axonal inputs that do not reach the spike initiation zone. Graph/population mechanisms:
    +uncalled infers missing transmitters (`connectome.infer_uncalled_nt`), +sex / @sex=female|male
    applies `sex_dimorphism`, @indiv=CV[:SEED] `individual_variability`, @age=DAYS `aging`,
    @turnover=STATE[:SEED] `structural_turnover`, @arbor=ZT|off `daily_arbor`, and
    @neurogenesis=RATE `neurogenesis`. Records cap at ARM_CAP."""
    base, *opts = text.split("@")
    feats = set(REF_FEATURES) if base.startswith("ref") else set()
    for sign, f in re.findall(r"([+-])(\w+)", base):
        (feats.add if sign == "+" else feats.discard)(f)
    if not feats <= set(FEATURES):
        raise ValueError(sorted(feats - set(FEATURES)))
    str_opts = ("excite", "axon", "damp", "loop", "scale", "scalei", "spont", "presyn",
                "sex", "indiv", "turnover", "arbor")
    opt = {k: (v if k in str_opts else float(v))
           for k, v in (o.split("=") for o in opts)}  # fmt: skip
    kept = parallel.PRECISION, gpu.CAP_OUT, heldout.BATCH
    # The current limit reads DELTA-sized voltages: f32 rounds its 7 mV threshold away.
    parallel.PRECISION = "f32" if "conductance" in feats else "f64"
    gpu.CAP_OUT, heldout.BATCH = ARM_CAP, ARM_BATCH
    try:
        with arm(c, frozenset(feats)) as (g, p):
            if "th" in opt:
                lif.THRESHOLD_ABOVE_REST = opt["th"]  # `arm` restores it
                p = dataclasses.replace(p, v_th=p.v_rest + opt["th"])
            if "inh" in opt:
                p = dataclasses.replace(p, inh_ratio=opt["inh"])
            if "alpha" in opt:
                size = c.in_synapses ** opt["alpha"] * ANCHOR_N ** (1 - opt["alpha"])
                g = connectome.Connectome(g.ptr, g.post, g.weight, g.neurons, size, g.modulatory)
            if "excite" in opt:  # a graph-level change: the GPU's routes read `modulatory`
                fast = g.modulatory & ~g.neurons.type.isin(opt["excite"].split("+")).to_numpy()
                g = connectome.Connectome(g.ptr, g.post, g.weight, g.neurons, g.in_synapses, fast)
            if "axon" in opt:
                g = axonal(g, opt["axon"])
            if "prox" in opt:
                g = proximity(g, opt["prox"])
            for key in ("damp", "loop"):  # REGEX:FACTOR, the excitatory edges among the matching types scaled
                if key in opt:
                    pattern, factor = opt[key].rsplit(":", 1)
                    core = np.flatnonzero(g.neurons.type.fillna("").astype(str).str.fullmatch(pattern).to_numpy())
                    inner = np.isin(g.pre, core) & np.isin(g.post, core) & (g.weight > 0)
                    weight = np.where(inner, g.weight * float(factor), g.weight).astype(np.float32)
                    g = connectome.Connectome(g.ptr, g.post, weight, g.neurons, g.in_synapses, g.modulatory)
            for key, sign in (("scale", 1), ("scalei", -1)):  # SRC>DST:FACTOR[,...] on the edges of that sign
                for each in opt[key].split(",") if key in opt else ():
                    pair, factor = each.rsplit(":", 1)
                    kind = g.neurons.type.fillna("").astype(str)
                    src, dst = (kind.str.fullmatch(x).to_numpy() for x in pair.split(">"))
                    hit = src[g.pre] & dst[g.post] & (g.weight * sign > 0)
                    weight = np.where(hit, g.weight * float(factor), g.weight).astype(np.float32)
                    g = connectome.Connectome(g.ptr, g.post, weight, g.neurons, g.in_synapses, g.modulatory)
            if "spont" in opt:  # REGEX:HZ, the spontaneous rate of the matching gustatory types
                pattern, hz = opt["spont"].rsplit(":", 1)
                n = g.neurons
                hit = (n["class"].astype(str) == "gustatory") & n.type.fillna("").astype(str).str.fullmatch(pattern)
                own = n["spontaneous_hz"] if "spontaneous_hz" in n else np.nan
                n = n.assign(spontaneous_hz=np.where(hit, float(hz), own))
                g = connectome.Connectome(g.ptr, g.post, g.weight, n, g.in_synapses, g.modulatory)
            if "premotor" in opt:  # FACTOR on the excitation among MN9's excitatory premotor cells
                g = premotor(g, opt["premotor"])
            if "coreinh" in opt:  # FACTOR on every inhibitory synapse onto those cells
                g = premotor(g, opt["coreinh"], inhibition=True)
            if "coreglu" in opt:  # FACTOR on the glutamatergic inhibition onto them
                g = premotor(g, opt["coreglu"], inhibition=True, nt="glutamate")
            if "relay" in opt:  # TAU: the first gustatory relays' excitation decays in TAU ms, equal area
                g = relayed(g, p, opt["relay"])
            if "presyn" in opt:  # K:TAU, GABA-B presynaptic inhibition of the sweet terminals
                presynaptic_sweet(*(float(v) for v in opt["presyn"].split(":")))
            if "sex" in opt:
                g = sex_dimorphism(g, opt["sex"])
            elif "sex" in feats:
                g = sex_dimorphism(g, "female")
            if "indiv" in opt:  # CV[:SEED], log-normal edge weight and resistance variability
                parts = opt["indiv"].split(":")
                g = individual_variability(g, float(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
            if "age" in opt:  # DAYS, young-adult reference 5.0
                g = aging(g, opt["age"])
            if "turnover" in opt:  # STATE[:SEED], wake (>0) / sleep (<0) scaling + structural turnover
                parts = opt["turnover"].split(":")
                g = structural_turnover(g, float(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
            if "arbor" in opt:  # ZT_HOURS or off, circadian s-LNv terminal remodeling
                raw = opt["arbor"].strip().lower()
                if raw not in ("off", "none", ""):
                    g = daily_arbor(g, float(raw))
            if "neurogenesis" in opt:  # INJURY_RATE, adult medulla/central reserve plasticity
                g = neurogenesis(g, opt["neurogenesis"])
            if "adapt" in opt:
                g = adapted(g, p, opt["adapt"])
            if "adaptscope" in opt:  # A: the autapse on the feeding stabilizer's cells alone (SCOPE)
                want = set(json.load(open(SCOPE))["scope"])
                g = adapted(g, p, opt["adaptscope"], np.flatnonzero(g.neurons.bodyId.isin(want).to_numpy()))
            if "mn9out" in opt:  # SCALE: MN9's premotors' edges onto MN9 scaled, on their second resource
                g = mn9_output(g, opt["mn9out"])
            yield g, p
    finally:
        parallel.PRECISION, gpu.CAP_OUT, heldout.BATCH = kept


def ladder(c: connectome.Connectome, text: str, seeds: int) -> tuple[dict, list[dict], list[str]]:
    """`heldout.score` under an arm per seed: the identity, each seed's summary and misses."""
    with spec(c, text) as (g, p):
        ident = model_identity.identity(g, p)
        scores, misses = [], []
        for s in range(seeds):
            try:
                df = heldout.score(g, p, s)
            except OverflowError:  # a run past ARM_CAP: about 12 Hz over the brain, ignited
                scores.append({})
                misses.append("censored (ignites)")
                continue
            scores.append(heldout.summary(df))
            misses.append(heldout.misses(df))
    return ident, scores, misses


def branches(base: session.Session, ms: float, groups: list[tuple[Stimulus, ...]],
             probe: Sequence[int] = (), record: Sequence[int] | None = None) -> Iterator[list[list[lif.Spikes]]]:  # fmt: skip
    """Each stimulus list forked from `base`'s settled state, every seed side by side, yielded a
    launch at a time so a caller can stop early: per group, one Spikes per seed on trial time,
    with `probe`'s voltages."""
    seeds = len(base.seeds)
    per = max(min(gpu.max_runs(base.c.n), LAUNCH_RUNS) // seeds, 1)
    for a in range(0, len(groups), per):
        chunk = groups[a : a + per]
        fork = base.fork(len(chunk))
        t0 = fork.t_ms
        got = [dataclasses.replace(s, t_ms=s.t_ms - t0, span=(s.span[0] - t0, s.span[1] - t0))
               for s in fork.run(ms, chunk if len(chunk) > 1 else chunk[0], probe=probe, record=record)]  # fmt: skip
        yield [got[k * seeds : (k + 1) * seeds] for k in range(len(chunk))]  # branch-major


def ignited(s: lif.Spikes, free: np.ndarray, ms: float) -> bool:
    """A censored run (any cap, or a neighbour's in its launch), one at the record cap, or its
    unforced network over the gate's ignition bound."""
    return s.censored or s.neuron.size >= gpu.CAP_OUT or s.rate(free, 0, ms) > reflexes.IGNITED_HZ


def pathway(c: connectome.Connectome, text: str, seeds: int = 3) -> pd.DataFrame:
    """Each screen positive driven at 50 Hz: its four strongest excitatory two-hop relays to MN9
    and both MN9s, probed 100 to 600 ms: mean and p99 depolarization, threshold, Hz, R ge, R gi."""
    a = sp.csr_matrix((c.weight.astype(float), (c.pre, c.post)), shape=(c.n, c.n))
    mn9 = c.select(reflexes.MN9)
    to_mn9 = np.asarray(a[:, mn9].sum(1)).ravel()
    rows = heldout.load()
    plan = {}
    for r in rows[(rows.assay == "screen") & rows.expected].itertuples():
        src = c.select(list(r.types))
        first = np.asarray(a[src].sum(0)).ravel()
        score = np.clip(first, 0, None) * np.clip(to_mn9, 0, None)
        hop = np.argsort(-score)[:4]
        plan[r.condition] = (src, np.r_[hop[score[hop] > 0], mn9], first)
    out = []
    with spec(c, text) as (g, p):
        rules = lif.rules(g, p)
        jobs = [(name, lif.Job(g, p, 600, (Stimulus(src, 50, 100, 600, driven=True),), s, probe))
                for name, (src, probe, _) in plan.items() for s in range(seeds)]  # fmt: skip
        got = []
        for k in range(0, len(jobs), ARM_BATCH):
            got += parallel.run_many([j for _, j in jobs[k : k + ARM_BATCH]])
    for name, (_, probe, first) in plan.items():
        runs = [o for (n, _), o in zip(jobs, got, strict=True) if n == name]
        for j, cell in enumerate(probe):
            v = np.stack([o.v[j, 1000:6000] for o in runs]) - rules["v_rest"][cell]
            ge, gi = (np.stack([o.g[j, i, 1000:6000] for o in runs]).mean() * rules["r"][cell]
                      for i in (0, 1))  # fmt: skip
            out.append((name, "MN9" if cell in mn9 else "relay", c.neurons.type.iloc[cell],
                        int(c.in_synapses[cell]), int(max(first[cell], 0)), int(to_mn9[cell]),
                        v.mean(), np.percentile(v, 99), rules["v_th"][cell] - rules["v_rest"][cell],
                        np.mean([o.rate(np.array([cell]), 100, 600) for o in runs]), ge, gi))  # fmt: skip
    return pd.DataFrame(out, columns=["positive", "role", "cell", "n_in", "from_type", "to_mn9",
                                      "mean_dv", "p99_dv", "th_dv", "hz", "r_ge", "r_gi"])  # fmt: skip


def onset(c: connectome.Connectome, text: str) -> None:
    """Where an arm's activity lives: rest and sugar at 100 Hz, unforced spikes per 100 ms from the
    baseline, the superclasses of the first 1,000 unforced spikers and of every unforced spike."""
    free = ~lif.terminals(c)
    sc = c.neurons.superclass.astype(str).to_numpy()
    with spec(c, text) as (g, p):
        gpu.CAP_OUT = 4 * ARM_CAP
        sugar = Stimulus(g.select(reflexes.SUGAR), 100, 200, 800)
        runs = parallel.run_many([lif.Job(g, p, 1000, (), 0), lif.Job(g, p, 1000, (sugar,), 0)])
    for name, s in zip(("rest", "sugar"), runs, strict=True):
        t, k = s.t_ms[free[s.neuron]], s.neuron[free[s.neuron]]
        h, e = np.histogram(t, np.arange(np.floor(min(t.min(initial=0), 0) / 100) * 100, 1001, 100))
        first = pd.unique(k[np.argsort(t, kind="stable")])[:1000]
        print(f"{text} {name}: censored {s.censored}, unforced spikes {t.size}, MN9 Hz "
              f"{[s.rate(np.array([m]), 250, 800) for m in g.select(reflexes.MN9)]}")  # fmt: skip
        print("  per 100 ms:", dict(zip(e[:-1].astype(int).tolist(), h.tolist(), strict=True)))
        print("  first spikers:", pd.Series(sc[first]).value_counts().head(6).to_dict())
        print("  all spikes:", pd.Series(sc[k]).value_counts().head(6).to_dict())


def protocol() -> dict[str, list[int]]:
    """His populations by name, read from his figures.ipynb's code cells."""
    nb = json.loads(open(f"{SHIU}/figures.ipynb", encoding="utf-8").read())  # noqa: SIM115, PTH123
    out = {}
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        for m in re.finditer(r"^(\w+)\s*=\s*(\[[\d,\s]*\])", src, re.M):
            out.setdefault(m.group(1), ast.literal_eval(m.group(2)))
        for m in re.finditer(r"^(id_mn9)\s*=\s*(\d+)", src, re.M):
            out.setdefault(m.group(1), [int(m.group(2))])
    return out


def types_and_ids() -> dict[str, list[int]]:
    with open(f"{SHIU}/sez_neurons.pickle", "rb") as f:  # noqa: PTH123
        return pickle.load(f)  # noqa: S301 - his own file, read for its id lists


def table3(runs: int = 30) -> pd.DataFrame:
    """His screen on his v630 graph at 50 and 100 Hz against Supp Table 3's MN9 columns."""
    g = flywire("630")
    index = pd.Series(np.arange(g.n), index=g.ids)
    mn9 = index[protocol()["ids_mn9"]].to_numpy()
    t3 = pd.read_excel(f"{SHIU}/supp_tables.xlsx", "Sup Table 3 Predicted MN9 vs. o", index_col=0)
    t3.index = t3.index.str.lower()
    rows = []
    for hz in (50, 100):
        cond = {k: Trial((Stimulus(index[v].to_numpy(), hz, 0, 1000),))
                for k, v in types_and_ids().items()}  # fmt: skip
        got = rates(g, cond, runs, seed=hz)
        for k in cond:
            pub = t3.loc[k.lower(), [f"{hz} Hz MN9_Left", f"{hz} Hz MN9_Right"]].to_numpy(float)
            rows.append((k, hz, *pub, *got.loc[k].to_numpy()[mn9]))
    return pd.DataFrame(rows, columns=["type", "hz", "pub_l", "pub_r", "sim_l", "sim_r"])


def _his(c: connectome.Connectome) -> tuple[Graph, connectome.Connectome]:
    """His MaleCNS graph on the GPU and a metadata-only `c`: the host copy of the edges is freed."""
    g = malecns(c)
    empty = np.zeros(c.n + 1, np.int64), np.empty(0, np.int32), np.empty(0, np.float32)
    return g, connectome.Connectome(*empty, c.neurons)


def main() -> None:
    blocks = ("table3", "his", "contract", "gate", "arm", "pathway", "onset")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("block", choices=blocks)
    ap.add_argument("arms", nargs="*", default=["ref"], help="arm spec (`spec`)")
    ap.add_argument("--seeds", type=int, help="6 for contract and gate, 3 for arm and pathway")
    a = ap.parse_args()
    a.seeds = a.seeds or (6 if a.block in ("contract", "gate") else 3)
    a.arm = a.arms[0]
    pd.set_option("display.width", 250)
    t0 = time.perf_counter()
    if a.block == "table3":
        t = table3()
        for hz, d in t.groupby("hz"):
            agree = ((d[["pub_l", "pub_r"]] > 0).any(axis=1) == (d[["sim_l", "sim_r"]] > 0).any(axis=1)).sum()
            r = [np.corrcoef(d[f"pub_{s}"], d[f"sim_{s}"])[0, 1] for s in "lr"]
            print(f"{hz} Hz: calls agree {agree}/{len(d)}; r L {r[0]:.4f} R {r[1]:.4f}")
        return
    c = connectome.load()
    if a.block in ("his", "contract", "gate"):
        g, c = _his(c)
    if a.block == "his":
        for side in ("L", None):
            df = his_score(g, c, side=side)
            print(f"his protocol, sugar side {side}:", {k: round(float(v), 3) for k, v in heldout.summary(df).items()})
            print(df[df.predicted != df.expected].round(3).to_string())
    elif a.block == "contract":
        dfs = heldout_score(g, c, a.seeds)
        for s, df in enumerate(dfs):
            print(f"seed {s}", {k: round(float(v), 3) for k, v in heldout.summary(df).items()}, heldout.misses(df))
        pd.concat(dfs, keys=range(len(dfs))).to_parquet(heldout.MALECNS)
    elif a.block == "gate":
        got = pd.DataFrame(gate_score(g, c, a.seeds))
        for key, _, (lo, hi) in reflexes.CHECKS:
            if key in got:
                inside = int(got[key].between(lo, hi).sum())
                print(f"{key:18s} median {got[key].median():9.3f}  {inside}/{a.seeds} in [{lo}, {hi}]")
    elif a.block == "arm":
        ident, scores, misses = ladder(c, a.arm, a.seeds)
        mean = {k: np.nanmean([s.get(k, np.nan) for s in scores]) for k in heldout.summary(heldout.shiu())}
        print(f"{a.arm} rules={ident['rules']} graph={ident['graph']} "
              + " ".join(f"{k} {v:.3f}" for k, v in mean.items()))  # fmt: skip
        for s, m in enumerate(misses):
            print(f"  seed {s} wrong: {m}")
    elif a.block == "pathway":
        print(pathway(c, a.arm, a.seeds).round(3).to_string())
    else:
        onset(c, a.arm)
    print(f"{time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
