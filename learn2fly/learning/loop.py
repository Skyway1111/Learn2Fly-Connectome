"""Step 13A: the learning loop's physiology, Cohn's sign and Hige's gain on one identity."""

# The record is research/learning/loop-physiology.md, the plan docs/plans/2026-09-17-loop.md.
# teaching.py holds step 8's instruments; this module holds the arms 13A declares.

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: 13A's sign, gain and loop blocks share the step's one home

from __future__ import annotations

import argparse
import contextlib
import sys
import time
import traceback
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly.build import build_hige
from learn2fly.core import connectome, lif, parallel
from learn2fly.learning import conditioning, learning, plasticity, retention, teaching
from learn2fly.learning.conditioning import OUTPUTS, PRIMARY
from learn2fly.mushroom_body import kenyon, pathway, representation
from learn2fly.olfaction import operating
from learn2fly.validation import reflexes

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from learn2fly.core.lif import Params

SEEDS = learning.SEEDS
MBON = ("class", "MBON")
KC = ("class", "Kenyon_Cell")

# The sign. Cohn 2015 Fig 3D and its supplement's genotypes: R53C03 (a gamma-4 MBON line) drives
# P2X2, and 2 mM ATP is injected onto the MBON's axons in vivo; the DANs' sytGCaMP is the read.
COMPARTMENTS = {"g2": ("PPL103",), "g3": ("PAM12",), "g4": conditioning.DANS, "g5": ("PAM01",)}
CALL = {"excited": 1, "inhibited": -1}
# Cohn names one gamma-4 MBON; which other cells R53C03 labels is not stated.
DRIVERS = {"MBON05": ("MBON05",), "MBON21 and MBON29": ("MBON21", "MBON29"), "all three": OUTPUTS}
DRIVE_HZ = (20.0, 50.0)  # forced on every cell of the driven types; ATP's rate is unrecorded
DRIVE_AT_MS, DRIVE_MS = 1000.0, 1000.0  # the drive, after a pre-window of its own length
# MBON05's DAN edges as the Davie-supported GluClalpha route, then as an excitatory glutamate
# route, which the gene list cannot exclude because it lists no such receptor.
RECEPTORS = {"inhibitory": 1.0, "excitatory": -1.0}
SIGN_SE = 2.0  # a sign is called where the seed mean clears this many standard errors
TWO_HOP_SHOWN = 5  # intermediate types listed per compartment

# The gain. Hige 2015's MBON-gamma1pedc in vivo under his 1 s OCT and MCH at 2%.
HIGE_OUTPUT = "MBON11"
HIGE_CUES = {"cs+": "OCT", "cs-": "MCH"}  # `kenyon.ODOURS` keys; OCT was his CS+
HIGE_CUE_MS = 1000.0
HOLDS = (-60.0, -70.0)  # "held at -70 or -60 mV": -60 declared, -70 the bracket
# Fig 3 used the cesium pipette with KCl 1 and QX-314. Fig 4 used the potassium pipette in both
# modes, whose one chloride is CaCl2 0.1 (teaching.PIPETTES).
PIPETTE = {"3D": teaching.PINNED_PIPETTE, "4H": "current clamp, CaCl2 0.1",
           "4E": "current clamp, CaCl2 0.1"}  # fmt: skip
DEVELOPMENT = ("4H", "cs+")  # the row the level is solved on; every other row is held out
LEVELS = (1.0, 2.0, 4.0, 8.0)
APL_WEIGHTS = (1.0, 0.5, 0.2, 0.0)  # APL-to-MBON, a fraction of the anatomy
CURRENT_CLAMP_MV = -60.0  # "held at around -60 mV by injecting hyperpolarizing current"
RESISTANCES = {"anatomy rule": None, "Hafez 2023": lif.R_IN["MBON-a3"][1]}  # MOhm on MBON11
# The APL's own whole-cell resistance: the loading control an odour runs at, then Chen's cell.
APL_LOADINGS = {"loading control": retention.ODOUR_APL_MOHM, "reference": lif.R_IN["APL"][1]}
# MBON11's spike threshold is unsourced, so the spike row reads it with the resistance: first the
# rule's `THRESHOLD_ABOVE_REST` over Hige's hold, then 28, 15 and 10 mV over it.
THRESHOLDS = (CURRENT_CLAMP_MV + lif.THRESHOLD_ABOVE_REST, -32.0, -45.0, -50.0)
HELD_SEM = 2.0  # a held-out row holds within this many of its bar's SEM
# The declared candidate: the APL weight whose solved level holds the most held-out rows, 0.5,
# and that level, Fig 4H's CS+ at -60 mV (loop-physiology.md). The frozen circuit is the reference.
LEVEL: float | None = 6.381
APL_AT = 0.5
SILENCED = {"none": (), **DRIVERS}  # the roadmap's arms, each type's both cells
# The output's range over MBON05's unrecorded resistance: the rule's, and the recorded MBON's.
OUTPUT_RESISTANCES = {"anatomy rule": None, "Hafez 2023": lif.R_IN["MBON-a3"][1]}


def level_table(level: float) -> dict:
    """`lif.ROUTES` with every KC-to-MBON edge at `level`, one level for the synapse."""
    return lif.ROUTES | {(KC, MBON): (level, 0.0)}


def mbons(c: connectome.Connectome) -> np.ndarray:
    return np.flatnonzero(lif.family(c, MBON))


def apl_graph(c: connectome.Connectome, weight: float) -> connectome.Connectome:
    """`c` with every APL-to-MBON edge at `weight` of the anatomy."""
    return c if weight == 1.0 else teaching.scaled(c, c.select(["APL"]), mbons(c), weight)


def reversal_of(pipette: str) -> float:
    """A pipette's chloride reversal in the model's frame, `teaching.reversals`' row."""
    return float(teaching.reversals().set_index("pipette").loc[pipette, "model_frame_mv"])


# The sign.


def receptor_graph(c: connectome.Connectome, factor: float) -> connectome.Connectome:
    """`c` with MBON05's edges onto every DAN scaled by `factor`; -1 is the excitatory route."""
    if factor == 1.0:
        return c
    dans = np.flatnonzero(lif.family(c, ("class", "DAN")))
    return teaching.scaled(c, c.select([PRIMARY]), dans, factor)


def dan_probes(c: connectome.Connectome) -> pd.DataFrame:
    """Every cell of each compartment's DAN types in `c`, in probe order."""
    rows = [(k, t, int(i)) for k, types in COMPARTMENTS.items() for t in types
            for i in c.select([t])]  # fmt: skip
    return pd.DataFrame(rows, columns=["compartment", "dan", "cell"])


def moved(s: lif.Spikes, k: int, cell: int, p: Params) -> dict[str, float]:
    """A probe's mean voltage over the drive less its pre-window's, and its evoked spikes."""
    a, w = p.steps(DRIVE_AT_MS), p.steps(DRIVE_MS)
    idx = np.array([cell])
    return {"dv_mv": float(s.v[k, a : a + w].mean() - s.v[k, a - w : a].mean()),
            "spikes": s.count(idx, DRIVE_AT_MS, DRIVE_AT_MS + DRIVE_MS)
            - s.count(idx, DRIVE_AT_MS - DRIVE_MS, DRIVE_AT_MS)}  # fmt: skip


def sign_runs(c: connectome.Connectome, p: Params, seeds: int, name: str) -> pd.DataFrame:
    """Every driver, rate and receptor arm on `c` live, and monosynaptically when `name` asks."""
    probes = dan_probes(c)
    jobs, keys = [], []
    for driver, types in DRIVERS.items():
        driven = c.select(list(types))
        for receptor, factor in RECEPTORS.items():
            graph = receptor_graph(c, factor)
            if name == "monosynaptic":  # every output but the driven cells' silenced
                graph = graph.silenced(np.setdiff1d(np.arange(c.n), driven))
            for hz in DRIVE_HZ:
                stim = [lif.Stimulus(driven, hz, DRIVE_AT_MS, DRIVE_AT_MS + DRIVE_MS)]
                ms = DRIVE_AT_MS + DRIVE_MS + conditioning.TAIL_MS
                jobs += [lif.Job(graph, p, ms, stim, seed, probes.cell.to_numpy())
                         for seed in range(seeds)]  # fmt: skip
                keys += [(driver, receptor, hz, seed) for seed in range(seeds)]
    rows = []
    for (driver, receptor, hz, seed), s in zip(keys, parallel.run_many(jobs), strict=True):
        for k, probe in enumerate(probes.itertuples()):
            rows.append({"graph": name, "driver": driver, "receptor": receptor, "hz": hz,
                         "seed": seed, "compartment": probe.compartment, "dan": probe.dan,
                         "censored": s.censored, **moved(s, k, probe.cell, p)})  # fmt: skip
    return pd.DataFrame(rows)


def call(mean: float, se: float) -> int:
    """+1, -1, or 0 where the seed mean does not clear SIGN_SE standard errors."""
    return int(np.sign(mean)) if abs(mean) > SIGN_SE * se else 0


def signs(df: pd.DataFrame) -> pd.DataFrame:
    """Per arm and compartment: the cell-mean change's seed mean, its SE, the call, Cohn's."""
    keys = ["graph", "driver", "receptor", "hz", "compartment"]
    per_seed = df.groupby([*keys, "seed"])[["dv_mv", "spikes"]].mean()
    out = per_seed.groupby(keys).agg(dv_mv=("dv_mv", "mean"), dv_se=("dv_mv", "sem"),
                                     spikes=("spikes", "mean"))  # fmt: skip
    out["call"] = [call(m, s) for m, s in zip(out.dv_mv, out.dv_se, strict=True)]
    out["cohn"] = [CALL[teaching.COHN["fig3d"][k]] for k in out.index.get_level_values(-1)]
    return out


def two_hop(c: connectome.Connectome, src: np.ndarray, dst: np.ndarray) -> tuple[float, pd.Series]:
    """The signed input share `src` gives `dst` directly, and through each intermediate type.

    A share is an edge's signed synapses over its target's input synapses, averaged over `dst`.
    Two inhibitory hops make a positive product, the disinhibition a longer route can carry.
    """
    share = c.weight / np.maximum(c.in_synapses[c.post], 1.0)
    out, onto = np.isin(c.pre, src), np.isin(c.post, dst)
    first = np.bincount(c.post[out], share[out], c.n)
    via = first[c.pre[onto]] * share[onto] / dst.size
    types = c.neurons.type.fillna("untyped").to_numpy()[c.pre[onto]]
    return float(share[out & onto].sum() / dst.size), pd.Series(via).groupby(types).sum()


def census_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> learning.Bounds:
    """The anatomy of a multisynaptic route: one hop and two from each driver, per compartment."""
    del circ, p, seeds
    rows = []
    for driver, types in DRIVERS.items():
        src = c.select(list(types))
        print(f"\n== two hops from {driver} onto each compartment's DANs, signed input shares")
        for compartment, dans in COMPARTMENTS.items():
            direct, via = two_hop(c, src, c.select(list(dans)))
            top = via.reindex(via.abs().sort_values(ascending=False).index)[:TWO_HOP_SHOWN]
            print(f"  {compartment}: direct {direct:+.2e}, two hops {via.sum():+.2e}, Cohn "
                  f"{teaching.COHN['fig3d'][compartment]}; largest: "
                  + ", ".join(f"{t} {v:+.1e}" for t, v in top.items()))  # fmt: skip
            rows.append((driver, compartment, direct, via.sum()))
    table = pd.DataFrame(rows, columns=["driver", "compartment", "direct", "two_hop"])
    g4 = table[(table.driver == PRIMARY) & (table.compartment == conditioning.GAMMA4)].iloc[0]
    direct = f"census: {PRIMARY}'s direct share onto the gamma-4 DANs, {g4.direct:+.2e}, inhibits"
    longer = f"census: {PRIMARY}'s two-hop share onto them, {g4.two_hop:+.2e}, excites"
    return [(direct, g4.direct < 0), (longer, g4.two_hop > 0)]


def sign_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> learning.Bounds:
    """Cohn Fig 3D by sign: each driver and receptor arm, monosynaptic, the circuit, the brain."""
    print(f"\n== sign: forced {DRIVE_HZ} Hz for {DRIVE_MS:g} ms on every cell of each driver, "
          f"{seeds} seeds; the DANs' mean voltage over the drive less the pre-window's")
    graphs = (("monosynaptic", circ.sub), ("circuit", circ.sub), ("brain", c))
    df = pd.concat([sign_runs(g, p, seeds, name) for name, g in graphs], ignore_index=True)
    df.to_parquet("data/loop-sign.parquet", index=False)
    table = signs(df)
    learning.show(table, 4)
    at = table.xs(DRIVE_HZ[0], level="hz")
    rows: learning.Bounds = [("sign: no run censored", not bool(df.censored.any()))]
    for graph, _ in graphs:
        for driver in DRIVERS:
            for receptor in RECEPTORS:
                arm = at.loc[(graph, driver, receptor)]
                agree = int((arm.call == arm.cohn).sum())
                rows.append((f"sign {graph}, {driver}, {receptor}: {agree} of {len(arm)} "
                             f"compartments carry Cohn's sign, calls {arm.call.to_dict()}",
                             agree == len(arm)))  # fmt: skip
    mono = at.loc[("monosynaptic", PRIMARY, "inhibitory", conditioning.GAMMA4)]
    rows.append((f"sign: {PRIMARY}'s frozen route inhibits the gamma-4 DANs monosynaptically, "
                 f"{mono.dv_mv:+.3f} mV", mono.call == -1))  # fmt: skip
    # Cohn Fig 3A: driving the gamma-4 and gamma-5 DANs inhibits the gamma-2 and gamma-3 DANs. A
    # dopaminergic spike lands on the modulatory state alone (`lif`'s event loop), so no DAN
    # changes another cell's membrane and the comparison has no operation to run on.
    return [*rows, ("sign: Cohn Fig 3A, the gamma-4 and gamma-5 DANs onto the others",
                    learning.UNSUPPORTED)]


# The gain.


def targets() -> pd.DataFrame:
    """Hige's pre-pairing bars, Figs 3D, 4H and 4E: panel, cue, value, SEM."""
    df = pd.read_parquet(build_hige.OUT)
    pre = df[df.panel.isin(list(PIPETTE)) & (df.x == "pre")]
    cue = pre.series.str.split().str[0]
    return pd.DataFrame({"panel": pre.panel, "cue": cue, "value": pre.value,
                         "sem": pre["sem"]}).set_index(["panel", "cue"])  # fmt: skip


def hige_cue(sub: connectome.Connectome, named: set[str], cue: str) -> list[lif.Stimulus]:
    """Hige's odour on the circuit's uniglomerular PNs, 2% through the dose model, for 1 s."""
    idx = np.flatnonzero(kenyon.uniglomerular(sub, named)).astype(np.int32)
    label = kenyon.ODOURS[HIGE_CUES[cue]]
    hz = representation.rates(sub, named, label, representation.protocol("hige"))
    t0 = conditioning.CUE_AT_MS
    return [lif.Stimulus(idx, 1.0, t0, t0 + HIGE_CUE_MS, scale=hz)]


def charges(g: np.ndarray, p: Params) -> dict[str, float]:
    """Hige's charge per pipette and hold: the clamp current over his window, less the pre's."""
    a, w = p.steps(conditioning.CUE_AT_MS), p.steps(conditioning.WINDOW_MS)
    out = {}
    for pipette in sorted({*PIPETTE.values(), teaching.QX_PIPETTE}):
        for hold in HOLDS:
            pc = -lif.clamp_current(g, hold, reversal_of(pipette)) * p.dt / 1000  # inward positive
            out[f"{pipette} at {hold:g}"] = float(pc[a : a + w].sum() - pc[a - w : a].sum())
    return out


def evoked_spikes(s: lif.Spikes, cell: int) -> int:
    """Spikes over Hige's window less the pre-window's: his spontaneous rate subtracted."""
    t0, w, idx = conditioning.CUE_AT_MS, conditioning.WINDOW_MS, np.array([cell])
    return s.count(idx, t0, t0 + w) - s.count(idx, t0 - w, t0)


@contextlib.contextmanager
def hige_preparation(apl_mohm: float = retention.ODOUR_APL_MOHM) -> Iterator[None]:
    """The declared KC frame and the APL loading an odour runs at, the control by default."""
    with kenyon.preparation(), conditioning.apl_resistance(apl_mohm):
        yield


@contextlib.contextmanager
def current_clamp(v_th: float | None = None) -> Iterator[None]:
    """MBON11 held at -60 mV by a constant current, a leak shift, under the potassium pipette."""
    # Its threshold is unsourced: None puts it `THRESHOLD_ABOVE_REST` over the hold, as the rule.
    kept = lif.FAMILIES
    lif.FAMILIES = kept | {("type", HIGE_OUTPUT): (CURRENT_CLAMP_MV, v_th, CURRENT_CLAMP_MV, None)}
    try:
        with teaching.reversal(reversal_of(PIPETTE["4E"]), ("type", HIGE_OUTPUT)):
            yield
    finally:
        lif.FAMILIES = kept


def hige_runs(  # noqa: PLR0913 - the circuit, the rules, the arms, the trials, the mode
    circ: conditioning.Circuit, p: Params, named: set[str], arms: Sequence[tuple[float, float]],
    seeds: int, *, clamp: bool, v_th: float | None = None,
) -> pd.DataFrame:  # fmt: skip
    """Each (level, APL weight) arm under both cues: charges in clamp, else current-clamp spikes."""
    cell = circ.outputs[HIGE_OUTPUT]
    k = conditioning.probe(circ).index(cell)
    a, w = p.steps(conditioning.CUE_AT_MS), p.steps(conditioning.WINDOW_MS)
    kcs = kenyon.kcs(circ.sub)

    def mode() -> object:
        return learning.no_threshold(HIGE_OUTPUT) if clamp else current_clamp(v_th)
    rows = []
    for level in sorted({at for at, _ in arms}):
        jobs, keys = [], []
        for weight in (a for at, a in arms if at == level):
            graph = apl_graph(circ.sub, weight)
            for cue in HIGE_CUES:
                stim = hige_cue(circ.sub, named, cue)
                jobs += [lif.Job(graph, p, conditioning.duration(), stim, seed,
                                 conditioning.probe(circ)) for seed in range(seeds)]  # fmt: skip
                keys += [(weight, cue, seed) for seed in range(seeds)]
        with operating.routes(level_table(level)), mode():
            got = parallel.run_many(jobs)
        for (weight, cue, seed), s in zip(keys, got, strict=True):
            read = charges(s.g[k], p) if clamp else {"spikes": evoked_spikes(s, cell)}
            t0, t1 = conditioning.CUE_AT_MS, conditioning.CUE_AT_MS + conditioning.WINDOW_MS
            active = {f"kc {name}": s.active_fraction(t0, t1, idx) for name, idx in kcs.items()}
            rows.append({"level": level, "apl": weight, "cue": cue, "seed": seed, **read,
                         "v_th": v_th, "gi_ns": float(s.g[k, 1, a : a + w].mean()),  # his window
                         **active, "censored": s.censored})  # fmt: skip
    return pd.DataFrame(rows)


def solve(grid: pd.DataFrame, target: float, column: str) -> float:
    """The level whose seed-mean `column` meets `target`, on the line through the grid."""
    mean = grid.groupby("level")[column].mean()
    slope, intercept = np.polyfit(mean.index.to_numpy(), mean.to_numpy(), 1)
    return float((target - intercept) / slope)


def unitaries(
    c: connectome.Connectome, sub: connectome.Connectome, p: Params, level: float
) -> dict[str, float]:
    """MBON11's and MBON05's unitary EPSP at `level`, APL silenced, as step 8 read it."""
    out = {}
    hige = conditioning.circuit(c, sub=sub, **learning.HIGE)
    for circ in (hige, conditioning.circuit(c, sub=sub)):
        graph = circ.sub.silenced(circ.sub.select(["APL"]))
        kcs = learning.cue_cells(circ)[: teaching.UNITARY_KCS]
        with operating.routes(level_table(level)):
            table = teaching.unitary(circ, p, graph, kcs)
        for output in {HIGE_OUTPUT, PRIMARY} & set(circ.outputs):
            out[output] = float(table[table.output == output].epsp_mv.mean())
    return out


def held(model: float, value: float, sem: float) -> bool:
    return abs(model - value) <= HELD_SEM * sem


def candidates(want: pd.DataFrame, solved: dict, confirm: pd.DataFrame, spikes: pd.DataFrame,
               units: dict) -> pd.DataFrame:  # fmt: skip
    """Per APL weight at its solved level: every held-out row's model value and its verdict."""
    table = []
    for a in APL_WEIGHTS:
        at = confirm[confirm.apl == a].groupby("cue").mean(numeric_only=True)
        pc = {(panel, cue): float(at.loc[cue, f"{PIPETTE[panel]} at {HOLDS[0]:g}"])
              for panel in ("3D", "4H") for cue in HIGE_CUES}  # fmt: skip
        entry = {"apl": a, "level": solved[a]}
        for (panel, cue), model in pc.items():
            entry[f"{panel} {cue}"] = model
            entry[f"{panel} {cue} holds"] = held(model, *want.loc[(panel, cue), ["value", "sem"]])
        for cue in HIGE_CUES:  # the pipette gap, whose GABA term the APL weight sets
            seen = want.loc[("3D", cue), "value"] - want.loc[("4H", cue), "value"]
            sem = float(np.hypot(want.loc[("3D", cue), "sem"], want.loc[("4H", cue), "sem"]))
            entry[f"gap {cue}"] = pc["3D", cue] - pc["4H", cue]
            entry[f"gap {cue} holds"] = held(entry[f"gap {cue}"], seen, sem)
        for name in RESISTANCES:
            arm = spikes[(spikes.v_th == THRESHOLDS[0]) & (spikes.apl == a)]
            got = arm[arm.resistance == name].groupby("cue").spikes
            for cue, count in got.mean().items():
                entry[f"4E {cue} {name}"] = count
                bar = want.loc[("4E", cue), ["value", "sem"]]
                entry[f"4E {cue} {name} holds"] = held(count, *bar)
            low, high = teaching.CASSENAER["range"]
            entry[f"unitary {name}"] = units[name, a][HIGE_OUTPUT]
            entry[f"unitary {name} holds"] = low <= units[name, a][HIGE_OUTPUT] <= high
            entry[f"MBON05 unitary {name}"] = units[name, a][PRIMARY]
        table.append(entry)
    return pd.DataFrame(table).set_index("apl")


def gain_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> learning.Bounds:
    """Hige's gamma1pedc trace: the level per APL weight, then every held-out row per resistance."""
    sub = circ.sub
    hige = conditioning.circuit(c, sub=sub, **learning.HIGE)
    named, want = kenyon.glomeruli(c), targets()
    cell = hige.outputs[HIGE_OUTPUT]
    print(f"\n== gain: {HIGE_OUTPUT} cell {cell}, {lif.resistance(sub)[cell]:.3f} GOhm by the "
          f"anatomy rule, under {list(HIGE_CUES.values())} at 2% for {HIGE_CUE_MS:g} ms, "
          f"{seeds} seeds; Hige's bars:")  # fmt: skip
    learning.show(want, 2)
    dev = f"{PIPETTE[DEVELOPMENT[0]]} at {HOLDS[0]:g}"
    target = float(want.loc[DEVELOPMENT, "value"])
    with hige_preparation():
        grid = hige_runs(hige, p, named, [(at, a) for at in LEVELS for a in APL_WEIGHTS], seeds,
                         clamp=True)  # fmt: skip
        on_dev = grid[grid.cue == DEVELOPMENT[1]]
        solved = {a: solve(on_dev[on_dev.apl == a], target, dev) for a in APL_WEIGHTS}
        arms = [(solved[a], a) for a in APL_WEIGHTS]
        confirm = hige_runs(hige, p, named, arms, seeds, clamp=True)
        spikes = []
        for name, mohm in RESISTANCES.items():
            with conditioning.resistance(("type", HIGE_OUTPUT), mohm):
                spikes += [hige_runs(hige, p, named, arms, seeds, clamp=False, v_th=v_th)
                           .assign(resistance=name) for v_th in THRESHOLDS]  # fmt: skip
        # The drive the level scales against, per class: the share of cells active in the window.
        drive = grid[grid.level == LEVELS[0]].groupby("cue")[[f"kc {k}" for k in kenyon.CLASSES]]
        print("\nthe share of each KC class active in Hige's window, at the loading control:")
        learning.show(drive.mean(), 4)
    with hige_preparation(APL_LOADINGS["reference"]):  # the loading bracket at the declared A
        loaded = hige_runs(hige, p, named, [(at, APL_AT) for at in LEVELS], seeds, clamp=True)
    at_ref = solve(loaded[loaded.cue == DEVELOPMENT[1]], target, dev)
    print(f"\nthe APL at Chen's {APL_LOADINGS['reference']:g} MOhm, A {APL_AT:g}: the level solves "
          f"at {at_ref:.3f} against {solved[APL_AT]:.3f} at the loading control; each class's "
          "active share at L 1:")  # fmt: skip
    learning.show(loaded[loaded.level == LEVELS[0]].groupby("cue")[
        [f"kc {k}" for k in kenyon.CLASSES]].mean(), 4)  # fmt: skip
    spikes = pd.concat(spikes, ignore_index=True)
    units = {}
    for name, mohm in RESISTANCES.items():
        with conditioning.resistance(("type", HIGE_OUTPUT), mohm):
            units |= {(name, a): unitaries(c, sub, p, solved[a]) for a in APL_WEIGHTS}
    runs = pd.concat([grid.assign(stage="grid"), confirm.assign(stage="confirm"),
                      spikes.assign(stage="spikes"), loaded.assign(stage="reference APL")],
                     ignore_index=True)  # fmt: skip
    runs.to_parquet("data/loop-gain.parquet", index=False)
    columns = [k for k in confirm.columns if " at " in k]
    print(f"\nthe grid, seed means: {HIGE_OUTPUT}'s charge in pC per pipette and hold")
    learning.show(grid.groupby(["cue", "apl", "level"])[[*columns, "gi_ns"]].mean(), 1)
    bracket = {f"at {hold:g} mV": {a: solve(on_dev[on_dev.apl == a], target,
                                              f"{PIPETTE[DEVELOPMENT[0]]} at {hold:g}")
                                   for a in APL_WEIGHTS} for hold in HOLDS}  # fmt: skip
    print(f"\nthe level per APL weight solved at each of Hige's holds, {HOLDS[0]:g} declared:")
    learning.show(pd.DataFrame(bracket).rename_axis("apl"), 3)
    print(f"the level solved on Fig {DEVELOPMENT[0]}'s {DEVELOPMENT[1]} at {HOLDS[0]:g} mV per "
          "APL weight, and the confirming runs:")  # fmt: skip
    learning.show(confirm.groupby(["apl", "level", "cue"])[[*columns, "gi_ns"]].mean(), 1)
    table = candidates(want, solved, confirm, spikes, units)
    band = [float(want.loc[("4E", "cs+"), "value"] + s * HELD_SEM * want.loc[("4E", "cs+"), "sem"])
            for s in (-1, 1)]  # fmt: skip
    reach = spikes[spikes.cue == "cs+"].groupby(["resistance", "v_th", "apl"]).spikes.mean()
    print(f"\nthe spike row reads the resistance and the threshold together: CS+ spikes per "
          f"resistance, threshold and APL weight, against Hige's {band[0]:.0f} to "
          f"{band[1]:.0f}")  # fmt: skip
    learning.show(reach.unstack("apl"), 1)
    inside = reach[(reach >= band[0]) & (reach <= band[1])]
    print(f"  pairs inside the band: {len(inside)} of {len(reach)}; "
          + ", ".join(f"{r} at {t:g} mV, APL {a:g}" for r, t, a in inside.index))  # fmt: skip
    print(f"\nper APL weight at its solved level: each held-out row and whether it holds within "
          f"{HELD_SEM:g} SEM, the unitary inside Cassenaer's {teaching.CASSENAER['range']} mV")
    learning.show(table.T.rename_axis("row"), 3)
    anatomy = reach.xs("anatomy rule")
    rows: learning.Bounds = [
        ("gain: no run censored", not bool(runs.censored.any())),
        (f"gain: the anatomy rule reaches Hige's spike count at some threshold, best "
         f"{anatomy.max():.0f} of {band[0]:.0f}", bool((anatomy >= band[0]).any())),
    ]  # fmt: skip
    for a, row in table.iterrows():
        rows += [(f"gain A {a:g} at level {row.level:.3f}: {key[:-6]} {row[key[:-6]]:.3f}",
                  bool(row[key])) for key in table.columns if key.endswith(" holds")]  # fmt: skip
    return [*rows, ("gain: the site of recording, soma against dendrite", learning.UNSUPPORTED)]


# The loop at the declared level.


def configurations(circ: conditioning.Circuit) -> list[tuple[str, dict, conditioning.Circuit]]:
    """The frozen circuit, then the declared candidate's routes and APL-to-MBON weight."""
    out = [("frozen", lif.ROUTES, circ)]
    if LEVEL is None:
        return out
    run = circ._replace(sub=apl_graph(circ.sub, APL_AT))
    return [*out, (f"level {LEVEL:g}, APL {APL_AT:g}", level_table(LEVEL), run)]


def loop_arms(circ: conditioning.Circuit) -> list[tuple[str, dict, conditioning.Circuit, dict]]:
    """Each configuration with its silenced arms; the candidate again on the excitatory route."""
    out = [(name, table, run, SILENCED) for name, table, run in configurations(circ)]
    if LEVEL is None:
        return out
    name, table, run, _ = out[-1]
    alt = run._replace(sub=receptor_graph(run.sub, RECEPTORS["excitatory"]))
    control = {k: SILENCED[k] for k in ("none", "all three")}  # the route, then its drift
    return [*out, (f"{name}, {PRIMARY} excitatory", table, alt, control)]


def silence_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> learning.Bounds:
    """The roadmap's silencing arms on step 8's teaching arm, keyed probes, at both levels."""
    rows: learning.Bounds = []
    frames = []
    for name, table, run, silenced in loop_arms(circ):
        for arm, types in silenced.items():
            graph = run.sub.silenced(run.sub.select(list(types))) if types else run.sub
            got, df = teaching.teaching_arm(c, run, p, seeds, f"{name}, {arm} silenced", graph,
                                            1.0, stream="13A", table=table)  # fmt: skip
            rows += got
            frames.append(df.assign(level=name, silenced=arm))
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet("data/loop-silence.parquet", index=False)
    dans = teaching.dan_rows(df)
    probe = dans[dans.arm.str.startswith("probe")]
    probes = probe.pivot_table(index=["level", "silenced"], columns="arm", values="per_pulse")
    probes["moved"] = probes["probe after"] - probes["probe before"]
    # The keyed probes share their rasters, but the pairing's 25 s leave the network at another
    # state; with every loop MBON silenced, what moves is that state, the drift control.
    drift = probes.moved.xs("all three", level="silenced")
    at_level = probes.index.get_level_values("level").map(drift).to_numpy()
    probes["through feedback"] = probes.moved - at_level
    cue = dans[dans.arm.str.startswith("cue ")].pivot_table(
        index=["level", "silenced"], columns="arm", values=["dan_outside", "gi_ns", "charge_pc"])
    print("\nthe gamma-4 DANs' response to reinforcement before and after one pairing, keyed "
          "probes, spikes per cell per pulse:")  # fmt: skip
    learning.show(probes, 6)
    print("the DANs under the cue alone, untrained and trained: spikes in the read window, the "
          "inhibitory conductance and the excitatory charge:")  # fmt: skip
    learning.show(cue, 4)
    frozen = probes.loc["frozen", "through feedback"]
    rows.append(("silence: at the frozen strengths no arm moves the probe through feedback",
                 bool((frozen == 0).all())))  # fmt: skip
    for (name, arm), moved in probes["through feedback"].drop("frozen").items():
        rows.append((f"silence: {name}, {arm} silenced, the probe moves {moved:+.6f} through "
                     "feedback", True))  # fmt: skip
    return rows


def output_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> learning.Bounds:
    """The outputs and DANs under 12R's odours at the frame, frozen and at the declared level."""
    named = kenyon.glomeruli(c)
    dilution = representation.protocol(retention.ODOUR_DILUTION)
    labels = tuple(dict.fromkeys(kenyon.ODOURS.get(x, x) for pair in pathway.PAIRS.values()
                                 for x in pair))  # fmt: skip
    frames = []
    with hige_preparation():
        for name, table, run in configurations(circ):
            for r_name, mohm in OUTPUT_RESISTANCES.items():
                if name == "frozen" and mohm is not None:
                    continue  # the resistance arm reads the candidate's output range
                with operating.routes(table), conditioning.resistance(("type", PRIMARY), mohm):
                    got = pathway.outputs(run, p, named, labels, seeds, dilution)
                frames.append(got.assign(level=f"{name}, {PRIMARY} {r_name}"))
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet("data/loop-output.parquet", index=False)
    print(f"\n== output: the outputs and the DANs under each odour at the frame and Turner's "
          f"dilution, {seeds} trials")  # fmt: skip
    learning.show(df.groupby(["level", "kind", "output", "odour"], sort=False)
                  [["charge_pc", "gi_ns", "peak_mv", "spikes"]].mean(), 3)  # fmt: skip
    primary = df[(df.output == PRIMARY) & (df.role == "output")].groupby("level").spikes.mean()
    rows: learning.Bounds = [("output: no run censored", not bool(df.censored.any()))]
    # 12R's reading stands at the frozen strengths, no spike, and the candidate must answer it.
    return rows + [(f"output {name}: {PRIMARY} spikes {value:.2f} per odour trial",
                    (value == 0) if name.startswith("frozen") else (value > 0))
                   for name, value in primary.items()]  # fmt: skip


def launch_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> learning.Bounds:
    """Step 8's launch table at the declared level: the loop at 10 ms and at the device block."""
    if LEVEL is None:
        return [("launch: no level declared", learning.UNSUPPORTED)]
    name, table, run = configurations(circ)[-1]
    return teaching.launch_block(c, run, p, seeds, table=table, label=f"the candidate, {name}")


BLOCKS = {"census": census_block, "gain": gain_block, "sign": sign_block,
          "silence": silence_block, "output": output_block, "launch": launch_block}  # fmt: skip


def main(seeds: int = SEEDS, only: Sequence[str] | None = None) -> int:
    """Every block under the identity and the rule hash; nonzero on a miss or a failed block."""
    t0 = time.perf_counter()
    c = connectome.load()
    p = reflexes.PARAMS
    circ = conditioning.circuit(c)
    conditioning.print_census(circ)
    rows: learning.Bounds = []
    for name, block in BLOCKS.items():
        if only is not None and name not in only:
            continue
        learning.identity(circ, p, plasticity.RULE, block=name, level=LEVEL, frame=kenyon.FRAME)
        started = time.perf_counter()
        try:
            checks = block(c, circ, p, seeds)
            rows += [(f"{name}: block ran", bool(checks)), *checks]
        except Exception:  # noqa: BLE001 - one block's defect must not cost the others' rows
            traceback.print_exc(file=sys.stdout)
            rows.append((f"{name}: block ran", False))
        print(f"{name} block wall {time.perf_counter() - started:.0f}s")
        sys.stdout.flush()
    result = learning.verdict(rows)
    print(f"\n{time.perf_counter() - t0:.0f}s; exit {result}; {learning.tally(rows)}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blocks", nargs="+", choices=list(BLOCKS), help="the blocks to run")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    args = ap.parse_args()
    raise SystemExit(main(args.seeds, args.blocks))
