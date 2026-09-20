"""Step 8: the teaching loop on the frozen circuit, the MBON's reversal, the pin, the DAN read."""

# The record is research/learning/teaching-loop.md, the plan
# docs/plans/2026-09-16-teaching.md.

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the reversal, the pin, the loop census and the report's blocks share one home

from __future__ import annotations

import argparse
import contextlib
import sys
import time
import traceback
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly.build import build_mb_synapses, build_routes
from learn2fly.core import connectome, gpu, lif, parallel
from learn2fly.learning import conditioning, learning, plasticity
from learn2fly.learning.conditioning import GAMMA4, HOLD_MV, OUTPUTS, PRIMARY
from learn2fly.learning.plasticity import Rule
from learn2fly.mushroom_body import kenyon
from learn2fly.olfaction import operating
from learn2fly.validation import reflexes

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from learn2fly.core.lif import Params, Stimulus

SEEDS = learning.SEEDS

# Hige 2015 STAR Methods, "In vivo whole-cell recordings", in mM. The saline is the Wilson lab's,
# the same one Inada used, so the external chloride matches odour-representation.md's 117.
SALINE = {"NaCl": (103.0, 1), "KCl": (3.0, 1), "CaCl2": (1.5, 2), "MgCl2": (4.0, 2),
          "NaHCO3": (26.0, 0), "TES": (5.0, 0), "NaH2PO4": (1.0, 0), "trehalose": (10.0, 0),
          "glucose": (10.0, 0)}  # (mM, chloride ions per formula unit)  # fmt: skip
# The two pipette solutions of the same section, chloride per formula unit beside each.
PIPETTES = {
    # Voltage clamp, the frame HOLD_MV lives in: cesium aspartate 140, HEPES 10, EGTA 1, KCl 1,
    # Mg-ATP 4, Na-GTP 0.5, biocytin hydrazide 13, QX-314 10. Only KCl is named as a chloride.
    "voltage clamp, KCl 1": {"KCl": (1.0, 1)},
    # The same solution if the QX-314 is the chloride salt, which the paper does not state.
    "voltage clamp, QX-314 chloride": {"KCl": (1.0, 1), "QX-314": (10.0, 1)},
    # Current clamp, where the spikes are read: L-potassium aspartate 125, HEPES 10, EGTA 1.1,
    # CaCl2 0.1, Mg-ATP 4, Na-GTP 0.5, biocytin hydrazide 13. CaCl2 is the only chloride.
    "current clamp, CaCl2 0.1": {"CaCl2": (0.1, 2)},
}
PINNED_PIPETTE = "voltage clamp, KCl 1"
QX_PIPETTE = "voltage clamp, QX-314 chloride"
CELSIUS = 25.0  # Hige states no recording temperature; Inada's 24 to 25 C is the same rig
GAS_CONSTANT, FARADAY = 8.314462618, 96485.33212  # J/(mol K), C/mol

# The KC-to-MBON unitary, step 1's named search. No Drosophila unitary or miniature KC-to-MBON
# current is published: Yamada, Davidson and Hige 2024 (J Physiol, 10.1113/JP285745) state "We
# were unable to analyze the miniature EPSCs, the size of which could have provided more
# mechanistic insight, due their small size." The one sourced unitary is a locust one.
CASSENAER = {"mv": 1.58, "sd": 1.11, "range": (0.55, 4.0), "pairs": 9,
             "source": "Cassenaer and Laurent 2007 Nature 448:709, locust KC to beta-lobe "
                       "neuron, sharp electrode in vivo, 2% of tested pairs connected"}  # fmt: skip
UNITARY_KCS = 24  # KCs forced one at a time, each its own unitary
UNITARY_GAP_MS = 100.0  # between forced KC spikes: five MBON membrane constants
UNITARY_READ_MS = 60.0  # the window a unitary's peak is read over
# Cohn 2015 (PMC4732734), the gamma-4 compartment's own recordings and the sign this step tests.
COHN = {
    "mini_pa": (0.0, 7.0),  # Fig S6A, spontaneous EPSC amplitudes in a gamma-4 MBON, control
    "mini_hold_mv": -70.0,  # "voltage clamp at nominally -70 mV", brain explant, n 6 control
    "evoked_pa": 2.0,  # Fig 6A, the calycal-stimulation EPSC before DAN activation, n 5
    # Fig 3D, the sign table: gamma-4 MBON activation onto the DANs of each compartment, with
    # its paired-t p value. Cohn's DAN traces are min-max normalized per trace, so sign and p
    # are the whole of the comparable content.
    "fig3d": {"g2": "inhibited", "g3": "inhibited", "g4": "excited", "g5": "excited"},
    "fig3d_p": {"g2": 1.61e-4, "g3": 1.57e-3, "g4": 6.61e-6, "g5": 1.30e-5},
}

OPTICAL_NS = 2.0  # conditioning.OPTICAL_NS' half-firing level, the reinforcement probe's drive
# The delivered count the 2 nS drive must stay between. `circuit-baseline.md`'s table reads 0.45
# to 0.51 spikes per cell per pulse on a 20 Hz cue; the block's 100 Hz cue depolarises the DANs
# through their own KC input, so the number is condition-dependent and the bound is the regime:
# some cells fire and none fires twice, the 2.2 ms refractory period outlasting the 1 ms pulse.
HALF_FIRING = (0.0, 1.0)
BASELINE_FIRING = (0.45, 0.51)  # the same drive's range on the frozen 20 Hz cue, for the report
CUE_HZ = 100.0  # the block's cue rate: at 20 Hz the DANs fire no spike of their own
ROUTE_LEVELS = (1.0, 2.0, 4.0, 8.0, 16.0)  # uniform KC-to-output transmission, above 1 too
APL_SCALES = (1.0, 0.5, 0.2, 0.1, 0.0)  # the APL-to-MBON weight as a fraction of the anatomy
PIN_TOLERANCE = 0.1  # of Cassenaer's mean: how far the solved level's realised unitary may sit
ODOUR = kenyon.DISSIMILAR[1]  # "PA", pentyl acetate: an ODOURS key with a DoOR entry
LOADED_MOHM = conditioning.APL_LOADED_MOHM  # the whole-cell loading control an odour cue runs at
DAN_PROBES = 4  # DAN cells probed per type, those with the most synapses from MBON05
# The declared convergence axis: the host rule path at one block, the reference, then 2, 10
# and 50 ms on it, then the kernel's own 1.8 ms block. `Session.run` hands the rule to the device
# and stops chunking whenever `RULE_ON_DEVICE` is unset and a launch length is given, so the
# host arms force it off.
LAUNCH_ARMS = ((f"{learning.FINE_MS:g} ms", learning.FINE_MS, False), ("2 ms", 2.0, False),
               ("10 ms", 10.0, False), ("50 ms", 50.0, False), ("block", 0.0, True))  # fmt: skip
CONVERGE = 1e-3  # every launch quantity's allowed relative gap from the reference arm
ALPHA1 = {"mbon": "MBON07", "dan": "PAM11"}  # Ichinose 2015's loop, MBON-alpha1 onto PAM-alpha1
GAMMA_DANS = {
    "PAM08": "g4",
    "PAM07": "g4",
    "PAM01": "g5",
    "PAM12": "g3",
    "PPL103": "g2",
    "PPL101": "g1 and pedc",
}  # build_mb_synapses.COMPARTMENT_DANS, the gamma lobe
# The compartments a trained cue's expression could also drive: Ichinose's alpha-1 loop first,
# then every gamma compartment but the reinforced one. One probed cell per type.
LOOP_DANS = {"PAM11": "a1", "PAM01": "g5", "PAM12": "g3", "PPL103": "g2", "PPL101": "g1pedc"}


# The reversal.


def nernst(inside_mm: float, outside_mm: float, celsius: float = CELSIUS, z: int = -1) -> float:
    """The equilibrium potential in mV for an ion of valence `z` at those concentrations."""
    rt_f = GAS_CONSTANT * (celsius + 273.15) / FARADAY * 1000
    return rt_f / z * np.log(outside_mm / inside_mm)


def chloride(solution: dict[str, tuple[float, int]]) -> float:
    """The solution's total chloride in mM: each salt's concentration times its chloride ions."""
    return sum(mm * per for mm, per in solution.values())


def reversals() -> pd.DataFrame:
    """Per pipette solution: its chloride, the Nernst reversal, and the model's frame."""
    # The model works uncorrected, as Hige and Inada do, so the corrected Nernst value shifts by
    # the junction potential (research/mushroom-body/odour-representation.md "Inada's preparation").
    out = chloride(SALINE)
    rows = []
    for name, pipette in PIPETTES.items():
        e_cl = nernst(chloride(pipette), out)
        rows.append({"pipette": name, "cl_in_mm": chloride(pipette), "cl_out_mm": out,
                     "e_cl_mv": e_cl, "model_frame_mv": e_cl + lif.JUNCTION_MV,
                     "below_hold": e_cl + lif.JUNCTION_MV < HOLD_MV})  # fmt: skip
    return pd.DataFrame(rows)


def pinned_reversal() -> float:
    """The MBON's inhibitory reversal in the model's frame, PINNED_PIPETTE's Nernst value."""
    return float(reversals().set_index("pipette").loc[PINNED_PIPETTE, "model_frame_mv"])


REVERSAL_SCOPE = ("type", PRIMARY)  # the recorded cell's family: Hige's pipette, not the network
HEMISPHERES = 2  # a type's cells: one per hemisphere


@contextlib.contextmanager
def reversal(mv: float | None, scope: tuple | None = REVERSAL_SCOPE) -> Iterator[None]:
    """The GABA-A reversal at `mv` on `scope`'s family for the block; `mv` None changes nothing.

    A recording preparation is one family's `lif.E_I_FAMILY` row, read per neuron by both
    kernels and by the clamp read. `scope` None moves the network constant `lif.E_I` instead,
    every GABA-receiving cell at once: the declared comparison arm, whose reach `scope()` counts.
    """
    kept, rows = lif.E_I, dict(lif.E_I_FAMILY)
    if mv is not None and scope is None:
        lif.E_I = mv
    elif mv is not None:
        lif.E_I_FAMILY[scope] = mv
    try:
        yield
    finally:
        lif.E_I = kept
        lif.E_I_FAMILY.clear()
        lif.E_I_FAMILY.update(rows)


def scope(sub: connectome.Connectome, key: tuple | None = None) -> pd.DataFrame:
    """Per class, the cells of `sub` with GABA input a reversal on `key` moves; None, all."""
    gaba = (sub.neurons.nt == "gaba").to_numpy()
    onto = np.bincount(sub.post, np.abs(sub.weight) * gaba[sub.pre], sub.n)
    labels = sub.neurons["class"].fillna(sub.neurons.type).fillna("unlabelled")
    hit = (onto > 0) & (True if key is None else lif.family(sub, key))
    table = pd.DataFrame({"class": labels[hit].to_numpy(), "gaba": onto[hit]})
    return (
        table.groupby("class")
        .gaba.agg(cells="size", gaba_synapses="sum")
        .sort_values("gaba_synapses", ascending=False)
    )


# The circuit, its probes and its strengths.


def scaled(
    sub: connectome.Connectome, pre: np.ndarray, post: np.ndarray, factor: float
) -> connectome.Connectome:
    """`sub` with the edges from `pre` onto `post` scaled by `factor`; anatomy elsewhere kept."""
    # `Connectome.silenced`'s idiom at any factor and on a named target: the derived
    # `in_synapses` stays the parent's, so every cell keeps its reference input resistance.
    hit = np.isin(sub.pre, pre) & np.isin(sub.post, post)
    return replace(sub, weight=np.where(hit, sub.weight * factor, sub.weight))


def apl_arm(circ: conditioning.Circuit, scale: float) -> connectome.Connectome:
    """The circuit's graph with every APL-to-output-MBON weight at `scale` of the anatomy."""
    if scale == 1.0:
        return circ.sub
    outputs = np.array([circ.outputs[t] for t in OUTPUTS])
    return scaled(circ.sub, circ.sub.select(["APL"]), outputs, scale)


def route_table(level: float) -> dict:
    """`lif.ROUTES` with every KC-to-output edge at `level`: `efficacy_scan`'s instrument."""
    # 13A's one level over every MBON is `loop.level_table`.
    return lif.ROUTES | {(("class", "Kenyon_Cell"), ("type", t)): (level, 0.0) for t in OUTPUTS}


def dan_cells(circ: conditioning.Circuit, mbon: int, per_type: int = DAN_PROBES) -> dict[str, int]:
    """Per DAN type, the `per_type` cells of `circ.dans` taking the most synapses from `mbon`."""
    types = circ.sub.neurons.type.to_numpy()
    onto = kenyon.inputs_from(circ.sub, np.array([mbon]))
    out = {}
    for t in conditioning.DANS:
        of_type = circ.dans[types[circ.dans] == t]
        for k, cell in enumerate(of_type[np.argsort(-onto[of_type])][:per_type]):
            out[f"{t}#{k}"] = int(cell)
    return out


def loop_probes(circ: conditioning.Circuit) -> dict[str, int]:
    """Per other-compartment DAN type, the cell of the circuit taking the most MBON synapses."""
    sub = circ.sub
    types = sub.neurons.type.to_numpy().astype(str)
    mbons = np.flatnonzero(pd.Series(types).str.startswith("MBON").to_numpy())
    onto = kenyon.inputs_from(sub, mbons)
    out = {}
    for t, compartment in LOOP_DANS.items():
        of_type = sub.select([t])
        if of_type.size:
            out[f"{t} {compartment}"] = int(of_type[np.argmax(onto[of_type])])
    return out


def probed(circ: conditioning.Circuit, per_type: int = DAN_PROBES) -> conditioning.Circuit:
    """`circ` with named DAN cells added to the probe registry, the plastic set untouched.

    The seam. `conditioning.probe` reads `Circuit.outputs`, and `Circuit.plastic` was built by
    `conditioning.circuit` before this call, so the rule's edges and roles do not move. The
    gamma-4 cells carry a `#` in their name and the other compartments' a space, so `dan_rows`
    and `loop_rows` separate them from the three output MBONs.
    """
    return circ._replace(outputs={**circ.outputs, **dan_cells(circ, circ.outputs[PRIMARY],
                                                              per_type), **loop_probes(circ)})  # fmt: skip


def dan_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The gamma-4 DAN probe rows, the reinforcement set's own cells."""
    return df[df.output.str.contains("#", regex=False)]


def loop_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The other compartments' DAN probe rows, one cell per type."""
    return df[df.output.str.contains(" ", regex=False)]


def mbon_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.output.isin(OUTPUTS) & (df.role == "output")]


class Runner(learning.Runner):
    """learning.Runner whose reinforcement is the optical drive instead of the commanded burst."""

    def __init__(self, *args: object, optical_ns: float | None = None, **kw: object) -> None:
        super().__init__(*args, **kw)
        self.optical_ns = optical_ns

    def cue_stimuli(  # noqa: PLR0913 - the base signature, which this overrides
        self, cells: np.ndarray, dans: np.ndarray, geometry: learning.Geometry, cue_at: float,
        isi: float | None, p: Params, cue_ms: float | None = None,
    ) -> list[Stimulus]:  # fmt: skip
        """The cue, then light at `optical_ns` over each pulse where the base forces a burst."""
        out = super().cue_stimuli(cells, dans, geometry, cue_at, isi, p, cue_ms)
        if isi is None or self.optical_ns is None:
            return out
        onsets = cue_at + isi + np.array(geometry.pulses)
        return [out[0], *(lif.Stimulus(dans, 0.0, t, t + conditioning.PULSE_MS,
                                       conductance_ns=self.optical_ns) for t in onsets)]  # fmt: skip


def from_snapshot(
    runner: Runner, arm: str, phase: str, stream: str | None = None, **key: object
) -> None:
    """One trial from the runner's mark, as `learning.branch` does, at the caller's phase."""
    runner.brain.restore(runner.snapshot)
    runner.trials = runner.pre_trials
    runner.trial(arm, phase, stream=stream, **key)


def dose(rule: Rule, dan_spikes: float) -> float:
    """The gamma-4 D the rule's own doses inject on a cued KC row for `dan_spikes` DAN spikes.

    `Rule.dop` decays with `km / vmax`, so a read after the 25 s interval is spent whatever the
    trial delivered. `Compartments.dose` is the per-spike increment the kernel adds, and the
    measured DAN spike count times it is the dose the rule saw, in pulse units.
    """
    comp = rule.comp
    col = plasticity.COMPARTMENTS.index(GAMMA4)
    return float(dan_spikes * comp.dose[comp.label == col].mean())


def cued_strength(rule: Rule, circ: conditioning.Circuit) -> float:
    """The mean gamma-4 strength on the cued KC-to-primary edges, the learned state."""
    col = plasticity.COMPARTMENTS.index(GAMMA4)
    return float(rule.w[:, learning.cued_edges(circ).to_numpy(), col].mean())


# The loops, anatomy.


def loops(c: connectome.Connectome) -> pd.DataFrame:
    """Every MBON-to-compartment-DAN edge of the graph, by type pair, transmitter and sides."""
    n = c.neurons
    types = n.type.to_numpy().astype(str)
    side = n.somaSide.to_numpy().astype(str)
    dans = sorted({d for by in build_mb_synapses.COMPARTMENT_DANS.values() for d in by})
    pre = c.pre
    hit = pd.Series(types).str.startswith("MBON").to_numpy()[pre] & np.isin(types, dans)[c.post]
    df = pd.DataFrame({"mbon": types[pre[hit]], "nt": n.nt.to_numpy()[pre[hit]],
                       "dan": types[c.post[hit]], "sign": np.sign(c.weight[hit]),
                       "ipsi": side[pre[hit]] == side[c.post[hit]],
                       "synapses": np.abs(c.weight[hit])})  # fmt: skip
    out = df.groupby(["mbon", "nt", "dan"]).agg(
        edges=("synapses", "size"), synapses=("synapses", "sum"), sign=("sign", "mean"),
    )  # fmt: skip
    out["ipsi_synapses"] = df[df.ipsi].groupby(["mbon", "nt", "dan"]).synapses.sum()
    return out.reset_index().fillna({"ipsi_synapses": 0.0})


def receptor_prior(clusters: Sequence[str] = ("PAM", "Dopaminergic", "MBON")) -> pd.DataFrame:
    """Davie 2018's glutamate-receptor calls on the DAN and MBON clusters: the route's prior.

    `build_routes.GENES` carries GluClalpha and mGluR and no ionotropic excitatory glutamate
    receptor, so a low call is silence about the gene list, not evidence of no route
    (research/methods/evidence.md, "Anatomy and model resolution").
    """
    df = pd.read_parquet(build_routes.TARGETS)
    genes = [*build_routes.GENES["glucl"], *build_routes.GENES["mglur"], "VGlut"]
    hit = (df.atlas == "davie") & df.cluster.isin(clusters) & df.gene.isin(genes)
    out = df[hit].pivot_table(index=["cluster", "cells"], columns="gene",
                              values=["mean", "fraction"])  # fmt: skip
    return out.reorder_levels([1, 0], axis=1).sort_index(axis=1)


def loop_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Per gamma DAN type, the excitatory and inhibitory MBON synapses it receives."""
    gamma = table[table.dan.isin(GAMMA_DANS)].assign(
        polarity=lambda t: np.where(t.sign > 0, "excitatory", "inhibitory")
    )
    out = gamma.pivot_table(index="dan", columns="polarity", values="synapses", aggfunc="sum",
                            fill_value=0.0)  # fmt: skip
    out.insert(0, "compartment", [GAMMA_DANS[d] for d in out.index])
    return out


# The blocks.


def reversal_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> learning.Bounds:
    """Hige's Nernst arithmetic, then the APL shunt rows at -60 and at the pinned reversal."""
    del c
    table = reversals()
    pinned = pinned_reversal()
    print(f"\n== the MBON's inhibitory reversal, Hige 2015 STAR Methods, Nernst at {CELSIUS:g} C, "
          f"external chloride {chloride(SALINE):g} mM, junction potential {lif.JUNCTION_MV:g} mV")  # fmt: skip
    learning.show(table, 4)
    print(f"pinned on {PINNED_PIPETTE}: E_I {pinned:.4g} mV in the model's frame against the "
          f"network's {lif.E_I:g}; at HOLD_MV {HOLD_MV:g} the driving force on the shunt goes "
          f"from {HOLD_MV - lif.E_I:+.4g} to {HOLD_MV - pinned:+.4g} mV")  # fmt: skip
    local = scope(circ.sub, REVERSAL_SCOPE)
    print(f"the recording preparation's scope, {REVERSAL_SCOPE} cells with GABA input:")
    learning.show(local, 0)
    print("the network arm's scope, every cell of the bounded circuit with GABA input:")
    learning.show(scope(circ.sub), 0)
    patterns = [(conditioning.FROZEN["cue"]["fraction"], conditioning.FROZEN["cue"]["hz"]),
                (conditioning.FRACTIONS[-1], conditioning.RATES_HZ[-1])]  # fmt: skip
    arms = (("network -60", None, None), (f"{PRIMARY} {pinned:.4g}", pinned, REVERSAL_SCOPE),
            (f"network {pinned:.4g}", pinned, None))  # fmt: skip
    frames = []
    for arm, mv, key in arms:
        with reversal(mv, key):
            frames.append(conditioning.apl_rows(circ, p, seeds, patterns).assign(arm=arm))
    df = pd.concat(frames, ignore_index=True)
    print(f"\nthe APL rows at the three arms, {seeds} seeds; circuit-baseline.md's table is the "
          "network -60 arm, and the family arm is the recording preparation:")  # fmt: skip
    print(conditioning.summary(df[df.output == PRIMARY], ["arm", "fraction", "hz", "apl"],
                               ("spikes", "charge_pc", "clamp_pc", "peak_mv", "gi_ns")))  # fmt: skip
    ref = df[(df.output == PRIMARY) & (df.role == "output") & (df.apl == "reference")]
    top = ref[(ref.fraction == patterns[1][0]) & (ref.hz == patterns[1][1])].groupby("arm")
    peak, clamp = top.peak_mv.mean(), top.clamp_pc.mean()
    base, family, network = (arm for arm, _, _ in arms)
    charge = ref.groupby(["arm", "fraction"]).charge_pc.mean().unstack(0)
    moved = float((charge[family] / charge[base] - 1).abs().max())
    print(f"\nat {patterns[1][0]:.0%} of the KCs at {patterns[1][1]:g} Hz the reference APL takes "
          f"{PRIMARY}'s peak from {peak.loc[base]:.2f} to {peak.loc[family]:.2f} mV on its own "
          f"family and to {peak.loc[network]:.2f} on the network arm, its mixed clamp charge from "
          f"{clamp.loc[base]:+.1f} to {clamp.loc[family]:+.1f} and {clamp.loc[network]:+.1f} pC; "
          f"the excitatory charge moves {moved:.2e} of itself, since it carries no GABA term")  # fmt: skip
    return [
        (
            f"reversal: every stated pipette but {QX_PIPETTE} puts E_Cl below {HOLD_MV:g} mV",
            bool(table[table.pipette != QX_PIPETTE].below_hold.all()),
        ),
        (
            f"reversal: the preparation's row reaches {REVERSAL_SCOPE} alone, "
            f"{int(local.cells.sum())} cells",
            set(local.index) <= {"MBON"} and int(local.cells.sum()) <= HEMISPHERES,
        ),
        (
            f"reversal: the pinned reversal on its own family lowers {PRIMARY}'s peak",
            bool(peak.loc[family] < peak.loc[base]),
        ),
        (
            f"reversal: the excitatory charge readout does not move with E_I, {moved:.1e}",
            moved < 1e-3,
        ),
        ("reversal: no APL run censored", not bool(df.censored.any())),
    ]


def unitary(
    circ: conditioning.Circuit, p: Params, graph: connectome.Connectome, kcs: np.ndarray
) -> pd.DataFrame:
    """One forced spike per KC, UNITARY_GAP_MS apart: each output's peak depolarisation in mV."""
    onsets = conditioning.CUE_AT_MS + np.arange(kcs.size) * UNITARY_GAP_MS
    stims = [lif.Stimulus(np.array([kc]), p.force_rate(), t, t + p.dt)
             for kc, t in zip(kcs, onsets, strict=True)]  # fmt: skip
    ms = float(onsets[-1] + UNITARY_READ_MS + conditioning.TAIL_MS)
    s = parallel.run_many([lif.Job(graph, p, ms, stims, 0, conditioning.probe(circ))])[0]
    rows = []
    for k, (t, role, cell) in enumerate(conditioning.probed(circ)):
        if role != "output":  # every output of the circuit it is handed, MBON11 on Hige's
            continue
        for kc, at in zip(kcs, onsets, strict=True):
            a, width = p.steps(at), p.steps(UNITARY_READ_MS)
            v = s.v[k, a : a + width]
            rows.append({"output": t, "cell": cell, "kc": int(kc),
                         "synapses": int(circ.plastic.query("pre == @kc and post == @cell")
                                         .synapses.sum()),
                         "epsp_mv": float(v.max() - v[0])})  # fmt: skip
    return pd.DataFrame(rows).assign(censored=s.censored)


_levels: dict[int, tuple[float, float]] = {}  # graph identity -> (level-1 unitary, solved level)


def pin_level(circ: conditioning.Circuit, p: Params) -> tuple[float, float]:
    """The frozen route's KC-to-primary unitary in mV, and the level that reaches Cassenaer's.

    The pin. `lif.ROUTES`' uniform KC-to-output level is the one strength a source constrains,
    and the only sourced unitary is a locust one, so the level is a cross-species assumption
    with its realised unitary reported beside it.
    """
    if id(circ.sub) not in _levels:
        table = unitary(circ, p, circ.sub.silenced(circ.sub.select(["APL"])),
                        learning.cue_cells(circ)[:UNITARY_KCS])  # fmt: skip
        mv = float(table[table.output == PRIMARY].epsp_mv.mean())
        _levels[id(circ.sub)] = mv, float(f"{CASSENAER['mv'] / mv:.4g}")
    return _levels[id(circ.sub)]


def pin_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> learning.Bounds:
    """The model's KC-to-MBON unitary against the only sourced one, then what a pin would cost."""
    del seeds
    primary = circ.outputs[PRIMARY]
    onto = circ.plastic[circ.plastic.post == primary]
    apl = circ.sub.select(["APL"])
    apl_syn = circ.sub.synapses(apl, np.array([primary]))
    print(f"\n== the KC-to-{PRIMARY} unitary, step 1's named search")
    print(f"{CASSENAER['source']}: {CASSENAER['mv']} +- {CASSENAER['sd']} mV, range "
          f"{CASSENAER['range']}, n {CASSENAER['pairs']} pairs. No Drosophila KC-to-MBON unitary "
          "or miniature current is published; Yamada, Davidson and Hige 2024 report the minis "
          "too small to analyse.")  # fmt: skip
    print(f"the model: {lif.G_SYN:g} nS per contact at gain {p.gain:g}, "
          f"{onto.synapses.mean():.1f} contacts per KC-to-{PRIMARY} edge on {len(onto)} edges, "
          f"{lif.resistance(circ.sub)[primary]:.3f} GOhm")  # fmt: skip
    # The cue's own cells, `PATTERN_SEED`'s order, not the best-connected: Cassenaer sampled
    # connected pairs, so a top-of-the-distribution draw would read high by construction.
    kcs = learning.cue_cells(circ)[:UNITARY_KCS]
    frames = []
    for arm, graph in (("reference", circ.sub), ("APL silenced", circ.sub.silenced(apl))):
        frames.append(unitary(circ, p, graph, kcs).assign(apl=arm))
    table = pd.concat(frames, ignore_index=True)
    print(f"\none forced KC spike, {UNITARY_KCS} of the cue's KCs {UNITARY_GAP_MS:g} ms apart, "
          "the peak depolarisation in mV at each output's soma:")  # fmt: skip
    learning.show(table.groupby(["apl", "output"]).agg(
        epsp_mv=("epsp_mv", "mean"), sd=("epsp_mv", "std"), low=("epsp_mv", "min"),
        high=("epsp_mv", "max"), synapses=("synapses", "mean")), 4)  # fmt: skip
    model_mv, level = pin_level(circ, p)
    below = model_mv < CASSENAER["range"][0]
    print(f"{PRIMARY}'s model unitary {model_mv:.4f} mV against the locust's {CASSENAER['mv']} "
          f"+- {CASSENAER['sd']}: below its recorded minimum {CASSENAER['range'][0]:g}: {below}. "
          f"The KC-to-output level that reaches the locust mean is {level:.4g}")  # fmt: skip
    with operating.routes(route_table(level)):
        realised = unitary(circ, p, circ.sub.silenced(apl), kcs)
    got = float(realised[realised.output == PRIMARY].epsp_mv.mean())
    print(f"at level {level:.4g} the realised unitary is {got:.4f} mV, "
          f"{got / CASSENAER['mv']:.3f} of the target; the other outputs read "
          + ", ".join(f"{t} {v:.3f} mV" for t, v in
                      realised.groupby("output").epsp_mv.mean().items()))  # fmt: skip
    # A unitary EPSP is the synapse times the cell's resistance, and the primary's resistance is
    # the anatomy rule's output, not a recording: the only recorded MBON input resistance in
    # `lif.R_IN` is MBON-alpha3's. The gap the pin closes may be either factor.
    r_model = float(lif.resistance(circ.sub)[primary])
    r_recorded = lif.R_IN["MBON-a3"][1] / 1000
    print(f"\n{PRIMARY}'s input resistance is {r_model:.3f} GOhm from R_X_N over its "
          f"{circ.sub.in_synapses[primary]:,.0f} input synapses, not from a recording. The one "
          f"recorded MBON resistance, MBON-a3's {r_recorded:.3f} GOhm (Hafez 2023, n 5), would "
          f"put the same synapse at about {model_mv * r_recorded / r_model:.3f} mV, "
          f"{'inside' if CASSENAER['range'][0] <= model_mv * r_recorded / r_model <= CASSENAER['range'][1] else 'outside'}"
          f" the locust range with no change to the route")  # fmt: skip
    print(f"the APL-to-MBON weight is the third candidate and the unconstrained one: "
          f"{apl_syn:.0f} APL synapses onto {PRIMARY} in MaleCNS, and no recording of "
          "APL-to-MBON current, conductance or voltage exists in any preparation.")  # fmt: skip
    # What a pin on either strength would have to be for the primary to spike, one seed. Each
    # `lif.ROUTES`, `lif.E_I` or `lif.R_IN` change re-solves `lif.reference_leak` on the full
    # graph, so the grid runs context by context and batches every job inside one.
    cells = conditioning.pattern(circ, conditioning.FROZEN["cue"]["fraction"])
    commanded = {f"frozen 5% {hz:g} Hz": [conditioning.commanded(cells, hz, conditioning.CUE_AT_MS)]
                 for hz in (conditioning.FROZEN["cue"]["hz"], CUE_HZ)}  # fmt: skip
    odour = [kenyon.odour_stimulus(circ.sub, kenyon.glomeruli(c), ODOUR, conditioning.CUE_AT_MS)]
    grid = []

    def read_arms(arms: list[tuple], stims: list, label: str, mv: float) -> None:
        """One `run_many` over `arms`, each (graph, level, scale), read into the grid."""
        jobs = [lif.Job(g, p, conditioning.duration(), stims, 0, conditioning.probe(circ))
                for g, _, _ in arms]  # fmt: skip
        for (_, at, scale), s in zip(arms, parallel.run_many(jobs), strict=True):
            grid.extend(conditioning.read(circ, s, conditioning.CUE_AT_MS, 0.0, p, stimulus=label,
                                          e_i=mv, level=at, apl_scale=scale, seed=0))  # fmt: skip

    for mv in (None, pinned_reversal()):  # the network's -60, then the preparation's own row
        e_i = lif.E_I if mv is None else mv
        with reversal(mv):
            for label, stims in commanded.items():
                # The APL-to-MBON sweep is a graph change, so every scale runs in one batch.
                read_arms([(apl_arm(circ, x), 1.0, x) for x in APL_SCALES], stims, label, e_i)
            for at in (*ROUTE_LEVELS[1:], level):  # a ROUTES change, one context each
                with operating.routes(route_table(at)):
                    for label, stims in commanded.items():
                        read_arms([(circ.sub, at, 1.0)], stims, label, e_i)
            with conditioning.apl_resistance(LOADED_MOHM):  # the odour cue's loading control
                read_arms([(circ.sub, 1.0, 1.0), (apl_arm(circ, 0.0), 1.0, 0.0)], odour,
                          f"odour {ODOUR}", e_i)  # fmt: skip
    df = pd.DataFrame(grid)
    out = mbon_rows(df)
    print("\nMBON spikes over the read window, one seed, by cue, reversal, KC route level and "
          "APL-to-MBON weight:")  # fmt: skip
    keys = ["stimulus", "e_i", "level", "apl_scale"]
    learning.show(out.pivot_table(index=keys, columns="output", values="spikes"), 1)
    print("their peak membrane voltage in mV, threshold -32:")
    learning.show(out.pivot_table(index=keys, columns="output", values="peak_mv"), 1)
    print("and their peak clamp current in pA at the hold, inward positive:")
    learning.show(out.pivot_table(index=keys, columns="output", values="peak_pa"), 0)
    frozen_arm = out[(out.level == 1.0) & (out.apl_scale == 1.0)]
    spiking = frozen_arm[frozen_arm.spikes > 0]
    pinned = out[(out.level == level) & (out.output == PRIMARY)]
    print(f"\nat the frozen strengths an output cell spikes in these arms: "
          f"{sorted(set(zip(spiking.stimulus, spiking.output, strict=True)))}; at the pinned "
          f"level {PRIMARY} spikes in {sorted(set(pinned[pinned.spikes > 0].stimulus))}")  # fmt: skip
    df.to_parquet("data/teaching-pin.parquet", index=False)
    return [
        (
            f"pin: the model's KC-to-{PRIMARY} unitary {model_mv:.3f} mV is below the locust's "
            f"recorded minimum {CASSENAER['range'][0]:g} mV",
            below,
        ),
        (
            f"pin: the solved level {level:.4g} realises {got:.3f} mV, within {PIN_TOLERANCE:.0%} of "
            f"the locust mean",
            abs(got / CASSENAER["mv"] - 1) <= PIN_TOLERANCE,
        ),
        (
            f"pin: {PRIMARY} does not spike at the frozen strengths at either reversal",
            not bool(len(frozen_arm[(frozen_arm.output == PRIMARY) & (frozen_arm.spikes > 0)])),
        ),
        (
            f"pin: {PRIMARY} spikes at the pinned level under a cue in the block's range",
            bool(len(pinned[pinned.spikes > 0])),
        ),
        (
            "pin: an output cell spikes at the frozen strengths under a cue in the block's range",
            bool(len(spiking)),
        ),
        ("pin: no run censored", not bool(df.censored.any())),
    ]


def loop_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> learning.Bounds:
    """The MBON-to-DAN census: Ichinose's alpha-1 loop, then gamma4 and the other compartments."""
    del p, seeds
    table = loops(c)
    alpha = table[(table.mbon == ALPHA1["mbon"]) & (table.dan == ALPHA1["dan"])]
    print(f"\n== the loops, anatomy, not physiology. Ichinose 2015's {ALPHA1['mbon']} onto "
          f"{ALPHA1['dan']}, MBON-alpha1 onto PAM-alpha1, in MaleCNS:")  # fmt: skip
    learning.show(alpha, 3)
    g4 = table[table.mbon.isin(OUTPUTS) & table.dan.isin(conditioning.DANS)]
    print(f"\ngamma4: {OUTPUTS} onto {conditioning.DANS}:")
    learning.show(g4.sort_values("synapses", ascending=False), 3)
    print("\nevery gamma compartment's DAN, the MBON synapses it receives by polarity:")
    learning.show(loop_summary(table), 0)
    types = circ.sub.neurons.type.to_numpy()
    inside = int(np.isin(types, [ALPHA1["mbon"], ALPHA1["dan"]]).sum())
    inhibitory, total = float(g4[g4.sign < 0].synapses.sum()), float(g4.synapses.sum())
    ipsi = float(g4.ipsi_synapses.sum() / total)
    print(f"\n{ALPHA1['mbon']} and {ALPHA1['dan']} cells inside the bounded circuit: {inside}. "
          f"The gamma-4 MBON-to-DAN projection is {inhibitory:.0f} of {total:.0f} synapses "
          f"inhibitory, {inhibitory / total:.1%}, all of it {PRIMARY}'s glutamate; "
          f"{ipsi:.1%} of it is ipsilateral, so the loop crosses the midline")  # fmt: skip
    print(f"Cohn 2015 Fig 3D on the same projection: the gamma-4 MBON {COHN['fig3d']['g4']} the "
          f"gamma-4 DANs, p {COHN['fig3d_p']['g4']:.2e}, and Cohn states the effect is "
          "multisynaptic, so sign is the whole of the comparison")  # fmt: skip
    print("\nthe route's transmitter audit, Davie 2018's calls through build_routes.GENES:")
    learning.show(receptor_prior(), 3)
    print(f"connectome.SIGN maps glutamate to -1, and GluClalpha is called on the PAM cluster, "
          f"so the model's inhibitory {PRIMARY}-to-PAM route carries a receptor prior; the gene "
          "list holds no ionotropic excitatory glutamate receptor, so it cannot exclude one")  # fmt: skip
    table.to_parquet("data/teaching-loops.parquet", index=False)
    return [
        (
            f"loops: {ALPHA1['mbon']} onto {ALPHA1['dan']} is present with ipsilateral synapses",
            bool(len(alpha)) and float(alpha.ipsi_synapses.sum()) > 0,
        ),
        (
            f"loops: the gamma-4 MBON-to-DAN projection is dominated by {PRIMARY}",
            str(g4.sort_values("synapses").iloc[-1].mbon) == PRIMARY,
        ),
        (
            "loops: the model's gamma-4 MBON-to-DAN sign matches Cohn Fig 3D",
            (inhibitory / total < 0.5) == (COHN["fig3d"]["g4"] == "excited"),
        ),
    ]


def teaching_arm(  # noqa: PLR0913 - the graph, the circuit, the brains, the arm and its strengths
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int, arm: str,
    graph: connectome.Connectome, level: float, stream: str | None = None,
    table: dict | None = None,
) -> tuple[learning.Bounds, pd.DataFrame]:  # fmt: skip
    """One arm: the DAN response to reinforcement before and after a pairing, and re-exposure.

    `stream` keys the probes, so the two reinforcement probes draw one raster and the two cue
    reads another; `table` replaces `route_table(level)`.
    """
    geometry = learning.RECORD._replace(hz=CUE_HZ)
    cells = learning.cue_cells(circ)
    rule = Rule.new(learning.comps(c, circ), seeds)
    run = probed(circ)._replace(sub=graph)
    probe = None if stream is None else f"{stream} probe"
    cue = None if stream is None else f"{stream} cue"
    with operating.routes(route_table(level) if table is None else table):
        runner = Runner(run, p, seeds, rule, cells, circ.dans, geometry, arm,
                        optical_ns=OPTICAL_NS)  # fmt: skip
        runner.trial("pre", "pre")
        runner.mark()
        # The reinforcement probe is itself a pairing, so it runs from the mark and is discarded
        # (research/methods/evidence.md, "Learning"). The pairing keeps the commanded burst.
        learning.branch(runner, conditioning.FORWARD_MS, "probe before", post=0, stream=probe)
        from_snapshot(runner, "cue untrained", "post", cue)
        runner.brain.restore(runner.snapshot)
        runner.trials = runner.pre_trials
        runner.optical_ns = None
        runner.trial("pairing", "pairing", conditioning.FORWARD_MS, fine=True)
        runner.optical_ns = OPTICAL_NS
        learned = cued_strength(runner.brain.rule, circ)
        runner.mark()
        learning.branch(runner, conditioning.FORWARD_MS, "probe after", post=0, stream=probe)
        from_snapshot(runner, "cue trained", "post", cue)
    df = runner.frame().assign(arm_block=arm)
    print(f"\nthe MBON rows, {arm}:")
    learning.show(mbon_rows(df).groupby(["arm", "output"])[
        ["spikes", "charge_pc", "peak_mv", "gi_ns", "roi"]].mean(), 4)  # fmt: skip
    print(f"the DAN rows, {arm}: probed cells' spikes and voltage, the set's spikes per cell per "
          "pulse:")  # fmt: skip
    cols = ["spikes", "per_pulse", "peak_mv", "gi_ns", "charge_pc", "dan_outside"]
    learning.show(dan_rows(df).groupby(["arm", "output"])[cols].mean(), 4)
    summary = dan_rows(df).groupby("arm")[cols].mean()
    # The whole set's spikes: the four pulses' where there are pulses, `per_pulse` being nan on a
    # cue-only read, plus the endogenous ones the read window holds outside them.
    summary["set_spikes"] = summary.per_pulse.fillna(0.0) * circ.dans.size * conditioning.PULSES \
        + summary.dan_outside  # fmt: skip
    summary["g4_dose"] = [dose(rule, x) for x in summary.set_spikes]
    print(f"the DAN set as a whole and the gamma-4 dose the rule's own doses inject, {arm}:")
    learning.show(summary, 6)
    print(f"the cued gamma-4 strength after the pairing: {learned:.6f} from {plasticity.W_START:g}")
    print(f"the other compartments' DANs under the same cue, {arm}: does a trained cue's "
          "expression drive them?")  # fmt: skip
    learning.show(loop_rows(df).groupby(["arm", "output"])[
        ["spikes", "dan_outside", "peak_mv", "gi_ns", "charge_pc"]].mean(), 4)  # fmt: skip
    per_arm = summary.per_pulse  # over the burst's 230 ms window, the loop readout
    gap = float(per_arm.get("probe after", np.nan) - per_arm.get("probe before", np.nan))
    cue_gap = float(summary.dan_outside.get("cue trained", np.nan)
                    - summary.dan_outside.get("cue untrained", np.nan))  # fmt: skip
    dose_gap = float(summary.g4_dose.get("cue trained", np.nan)
                     - summary.g4_dose.get("cue untrained", np.nan))  # fmt: skip
    print(f"{arm}: the DAN response to reinforcement moves {gap:+.4f} spikes per cell per pulse "
          f"across one pairing; the trained cue alone moves the DAN set {cue_gap:+.2f} spikes in "
          f"the read window and the gamma-4 dose {dose_gap:+.4g} pulse units")  # fmt: skip
    commanded = df[~df.arm.str.startswith("probe")]
    return learning.frame_bounds(commanded, arm) + [
        (f"{arm}: the pairing depressed the cued gamma-4 strength", learned < plasticity.W_START),
    ], df


def optical_delivery(circ: conditioning.Circuit, p: Params, seeds: int) -> pd.DataFrame:
    """The 2 nS drive's spikes per DAN per pulse in `conditioning`'s own 5 ms pulse windows.

    `learning.dan_timing` counts over the commanded burst's 230 ms window, which is the right
    window for a loop readout and the wrong one for a delivered count, so the roadmap's
    verification runs here against `circuit-baseline.md`'s table on its own 5 ms windows.
    """
    cue, first = conditioning.CUE_AT_MS, conditioning.CUE_AT_MS + conditioning.FORWARD_MS
    rows = []
    for hz in (conditioning.FROZEN["cue"]["hz"], CUE_HZ):
        jobs = [j._replace(stimuli=[*j.stimuli, *conditioning.optical(circ.dans, first, OPTICAL_NS)])
                for j in conditioning.cue_jobs(circ, p, seeds, conditioning.FROZEN["cue"]["fraction"], hz)]  # fmt: skip
        for seed, s in enumerate(parallel.run_many(jobs)):
            rows.append({"cue_hz": hz, "seed": seed, "censored": s.censored,
                         **conditioning.dan([s], circ.dans, first, cue)})  # fmt: skip
    return pd.DataFrame(rows)


def teaching_block(
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int
) -> tuple[learning.Bounds, pd.DataFrame]:
    """The frozen arm, the KC-route hypothesis arm that closes the loop, and its silenced control."""
    quiet = circ.sub.silenced(np.array([circ.outputs[t] for t in OUTPUTS]))
    _, level = pin_level(circ, p)
    # The silenced arm is the matched no-feedback control: it draws the same rasters as the
    # others, so the drift a new raster puts between the two probes is read off it directly.
    arms = (
        ("frozen", circ.sub, 1.0),
        (f"KC route {level:.4g}", circ.sub, level),
        (f"KC route {level:.4g}, MBON output silenced", quiet, level),
    )
    print(f"\n== teaching: the reinforcement probe at {OPTICAL_NS:g} nS on a "
          f"{conditioning.FROZEN['cue']['fraction']:.0%} cue at {CUE_HZ:g} Hz, "
          f"{len(dan_cells(circ, circ.outputs[PRIMARY]))} DAN cells probed")  # fmt: skip
    pulses = [f"pulse{k + 1}" for k in range(conditioning.PULSES)]
    delivery = optical_delivery(circ, p, seeds)
    print(f"the drive's delivered count in {conditioning.PULSE_WINDOW_MS:g} ms windows, the "
          f"window circuit-baseline.md's {BASELINE_FIRING} row uses, by cue rate:")  # fmt: skip
    learning.show(delivery.groupby("cue_hz")[[*pulses, "dan_outside", "censored"]].mean(), 4)
    at_20 = delivery[delivery.cue_hz == conditioning.FROZEN["cue"]["hz"]][pulses].to_numpy().mean()
    at_cue = delivery[delivery.cue_hz == CUE_HZ][pulses].to_numpy().mean()
    print(f"{at_20:.4f} spikes per cell per pulse on the frozen {conditioning.FROZEN['cue']['hz']:g} "
          f"Hz cue against {BASELINE_FIRING}, and {at_cue:.4f} on the block's {CUE_HZ:g} Hz cue, "
          "which depolarises the DANs through their own KC input")  # fmt: skip
    rows: learning.Bounds = [
        (
            f"teaching: the {OPTICAL_NS:g} nS drive delivers {at_20:.3f} spikes per cell per pulse "
            f"on the 20 Hz cue, inside {BASELINE_FIRING}",
            BASELINE_FIRING[0] <= at_20 <= BASELINE_FIRING[1],
        ),
        (
            f"teaching: the same drive delivers {at_cue:.3f} on the {CUE_HZ:g} Hz cue, the "
            f"half-firing regime {HALF_FIRING}",
            HALF_FIRING[0] < at_cue < HALF_FIRING[1],
        ),
        ("teaching: no delivery run censored", not bool(delivery.censored.any())),
    ]
    frames = []
    for arm, graph, level in arms:
        got, df = teaching_arm(c, circ, p, seeds, arm, graph, level)
        rows += got
        frames.append(df)
    table = pd.concat(frames, ignore_index=True)
    probe = dan_rows(table[table.arm.str.startswith("probe")])
    print("\nthe DAN response to a reinforcement pulse, before and after one pairing, per arm, "
          "spikes per cell over each pulse's 230 ms window:")  # fmt: skip
    probes = probe.pivot_table(index="arm_block", columns="arm", values="per_pulse")
    probes["moved"] = probes["probe after"] - probes["probe before"]
    # The two probes run from different snapshots, so they draw different rasters; the silenced
    # arm shares those rasters and carries no feedback, so its move is that drift alone.
    drift = float(probes.moved[arms[-1][0]])
    probes["through feedback"] = probes.moved - drift
    learning.show(probes, 6)
    cue = dan_rows(table[table.arm.str.startswith("cue ")])
    print("the DAN set's spikes in the read window under the cue alone, trained against "
          "untrained, and the same subtraction:")  # fmt: skip
    window = cue.pivot_table(index="arm_block", columns="arm", values="dan_outside")
    window["moved"] = window["cue trained"] - window["cue untrained"]
    window["through feedback"] = window.moved - float(window.moved[arms[-1][0]])
    learning.show(window, 4)
    loop = float(probes["through feedback"][arms[1][0]])
    re_exposed = float(window["through feedback"][arms[1][0]])
    rows += [
        (
            "teaching: the silenced arm reproduces the frozen arm's probe move, the drift control",
            abs(float(probes.moved["frozen"]) - drift) < 1e-12,
        ),
        (
            f"teaching: the pinned arm's DAN response to reinforcement moves {loop:+.4f} spikes per "
            f"cell per pulse through MBON feedback",
            True,
        ),
        (
            f"teaching: the trained cue alone moves the DAN set {re_exposed:+.2f} spikes through "
            "MBON feedback",
            True,
        ),
    ]
    return rows, table


def launch_block(  # noqa: PLR0913 - the block's four, the route table and its name
    c: connectome.Connectome, circ: conditioning.Circuit, p: Params, seeds: int,
    table: dict | None = None, label: str | None = None,
) -> learning.Bounds:  # fmt: skip
    """Currents, spikes, teaching signals and learned state across launch lengths, one raster.

    `table` replaces the pinned level's route table, and `label` names it in the report.
    """
    _, level = pin_level(circ, p)
    table = route_table(level) if table is None else table
    label = f"KC route {level:.4g}" if label is None else label
    print(f"\n== launch: the {CUE_HZ:g} Hz cue and the optical reinforcement at "
          f"{[a for a, _, _ in LAUNCH_ARMS]} on matched input, {label} so the loop "
          "is live")  # fmt: skip
    run = probed(circ)
    geometry = learning.RECORD._replace(hz=CUE_HZ)
    rule = Rule.new(learning.comps(c, circ), seeds)
    strengths = {}
    was, parallel.RULE_ON_DEVICE = parallel.RULE_ON_DEVICE, False
    on_card = was is not False and gpu.available()
    try:
        with operating.routes(table):
            runner = Runner(run, p, seeds, rule, learning.cue_cells(circ), circ.dans, geometry,
                            "launch", optical_ns=OPTICAL_NS)  # fmt: skip
            runner.trial("pre", "pre")
            runner.mark()
            for arm, ms, on_device in LAUNCH_ARMS:
                parallel.RULE_ON_DEVICE = on_device and on_card
                runner.brain.restore(runner.snapshot)
                runner.trials = runner.pre_trials
                runner.trial(arm, "pairing", conditioning.FORWARD_MS, launch_ms=ms)
                strengths[arm] = runner.brain.rule.w.copy()
    finally:
        parallel.RULE_ON_DEVICE = was
    df = runner.frame()
    pairing = df[df.phase == "pairing"]
    print("\nMBON currents and spikes per launch length:")
    learning.show(mbon_rows(pairing).groupby(["arm", "output"])[
        ["charge_pc", "spikes", "peak_mv", "gi_ns", "factor", "roi"]].mean(), 6)  # fmt: skip
    mask = runner.brain.rule.comp.share > 0
    # `learning.Runner` names this block "launch" and so counts `dan_endogenous`, every DAN spike
    # in the read window that the raster did not force: under light that is all of them.
    teach = dan_rows(pairing).groupby("arm")[
        ["spikes", "per_pulse", "peak_mv", "gi_ns", "dan_outside", "dan_endogenous"]].mean()  # fmt: skip
    teach["g4_dose"] = [dose(rule, x * circ.dans.size * conditioning.PULSES + y)
                        for x, y in zip(teach.per_pulse, teach.dan_outside, strict=True)]  # fmt: skip
    teach["mean_log_w"] = [float(np.log(np.maximum(strengths[a][:, mask],
                                                   np.finfo(float).tiny)).mean())
                           for a in teach.index]  # fmt: skip
    print("the teaching signal and the learned state per launch length:")
    learning.show(teach, 9)
    ref = LAUNCH_ARMS[0][0]
    primary = mbon_rows(pairing).query("output == @PRIMARY")
    at_ref = primary[primary.arm == ref].charge_pc
    # Every pairing here is the optical probe, not the commanded burst, so the burst's delivered
    # count is not a bound of this block; `per_pulse` is reported in the table above instead.
    rows = learning.frame_bounds(df.drop(columns=["per_pulse"]), "launch")
    # One bound on the loop's quantities (14R): each mean's relative gap from the reference
    # within CONVERGE, the strength's in log units, so the trial CV bounds nothing here.
    for arm, _, _ in LAUNCH_ARMS[1:]:
        error = float(abs(primary[primary.arm == arm].charge_pc.mean() / at_ref.mean() - 1))
        delta = float(abs(teach.mean_log_w[arm] - teach.mean_log_w[ref]))
        teach_gap = float(abs(teach.per_pulse[arm] / teach.per_pulse[ref] - 1))
        dose_gap = float(abs(teach.g4_dose[arm] / teach.g4_dose[ref] - 1))
        print(f"launch {arm}: {PRIMARY} charge relative gap {error:.3g}; mean log strength delta "
              f"{delta:.3g}; DAN spikes per cell per pulse relative gap {teach_gap:.3g}; gamma-4 "
              f"dose relative gap {dose_gap:.3g}")  # fmt: skip
        rows += [
            (f"launch {arm}: {PRIMARY} charge within {CONVERGE:g} of {ref}", error <= CONVERGE),
            (f"launch {arm}: mean log strength within {CONVERGE:g} of {ref}", delta <= CONVERGE),
            (f"launch {arm}: the gamma-4 dose within {CONVERGE:g} of {ref}", dose_gap <= CONVERGE),
            (f"launch {arm}: DAN spikes per cell per pulse within {CONVERGE:g} of {ref}",
             teach_gap <= CONVERGE),
        ]
    df.to_parquet("data/teaching-launch.parquet", index=False)
    return rows


def main(seeds: int = SEEDS, only: Sequence[str] | None = None) -> int:
    """Every block under the identity and the rule hash; nonzero on a miss or a failed block."""
    t0 = time.perf_counter()
    c = connectome.load()
    p = reflexes.PARAMS
    circ = conditioning.circuit(c)
    conditioning.print_census(circ)
    rows: learning.Bounds = []
    tables: list[pd.DataFrame] = []

    def teaching(*args: object) -> learning.Bounds:
        got, table = teaching_block(*args)
        tables.append(table)
        return got

    blocks = (("reversal", reversal_block), ("pin", pin_block), ("loop", loop_block),
              ("teaching", teaching), ("launch", launch_block))  # fmt: skip
    for name, block in blocks:
        if only is not None and name not in only:
            continue
        learning.identity(circ, p, plasticity.RULE, block=name, reversal=pinned_reversal(),
                          reversal_scope=REVERSAL_SCOPE, optical_ns=OPTICAL_NS,
                          cue_hz=CUE_HZ)  # fmt: skip
        started = time.perf_counter()
        try:
            checks = block(c, circ, p, seeds)
            if not isinstance(checks, list) or not checks:
                raise ValueError(f"{name} returned no declared bounds")
            rows += [(f"{name}: block ran", True), *checks]
        except Exception:  # noqa: BLE001 - one block's defect must not cost the others' rows
            traceback.print_exc(file=sys.stdout)
            rows.append((f"{name}: block ran", False))
        print(f"{name} block wall {time.perf_counter() - started:.0f}s")
        sys.stdout.flush()
    if tables:
        pd.concat(tables, ignore_index=True).to_parquet("data/teaching-dans.parquet", index=False)
    result = learning.verdict(rows)
    print(f"\n{time.perf_counter() - t0:.0f}s; exit {result}; {learning.tally(rows)}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reversal", action="store_true", help="the Nernst table alone, no card")
    ap.add_argument("--census", action="store_true", help="the MBON-to-DAN loops alone, no card")
    ap.add_argument("--blocks", nargs="+", help="the blocks to run")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    args = ap.parse_args()
    if args.reversal:
        learning.show(reversals(), 4)
        raise SystemExit(0)
    if args.census:
        table = loops(connectome.load())
        learning.show(table.sort_values("synapses", ascending=False).head(40), 3)
        learning.show(loop_summary(table), 0)
        raise SystemExit(0)
    raise SystemExit(main(args.seeds, args.blocks))
