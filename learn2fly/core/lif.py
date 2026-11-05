"""Conductance LIF on a Connectome: numba kernel with Brian2's step order and refractory rules."""

# file-length-ok: the per-family tables with their sources and the kernel they feed share one home

from __future__ import annotations

import weakref
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from numba import config, njit, prange, set_num_threads

from learn2fly import DATA

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core.connectome import Connectome

SPIKE_CAP = 20_000_000
# parallel integration writes spikers into disjoint per-chunk scratch ranges
CHUNKS = 256
# The integration pass barriers every 0.1 ms step, so a thread sharing a core with anything
# else stalls all of them. Two cores free: 0.38 s per simulated s against 0.59 with all 16.
set_num_threads(max(1, config.NUMBA_NUM_THREADS - 2))

# Synapses are conductances with reversal potentials; each constant's recording and the
# reasons for it are in research/olfaction/physiology-sources.md "Conductances".
E_E, E_I = 0.0, -60.0  # mV: nicotinic and GABA-A reversal
# The GABA-A reversal per postsynaptic family, mV, the network's E_I elsewhere: a recorded
# preparation's own chloride, read per neuron by `rules` so both kernels take the cell's.
E_I_FAMILY = {
    # Inada 2017 Fig 5D's -10 mV saturation solved at the model's APL conductance, uncorrected,
    # -91.4 corrected; the pipette's -109.3 is the declared alternative (kc-reversal.md).
    ("class", "Kenyon_Cell"): -78.4,
}
# mV: the slow GABA-B route's reversal, potassium, by calculation for the recording solutions
# (Gouwens and Wilson 2009); no fly GABA-B reversal has been measured.
E_K = -97.0
G_SYN = 0.1  # nS per synaptic contact (Tobin 2017); `gain` scales it
# R_X_N / in_synapses is the input resistance of every family R_IN does not record: R x N is
# near-invariant over the recorded families, the geometric mean pinned by `r_x_n` (gain-wall.md).
R_X_N = 4294.63
TAU_MOD = 1000.0  # ms, the modulatory state m's decay; nothing reads m until step 2's rule
# mV of a graded cell's rectified drive per block event, a declared unit. Both kernels read it
# at launch (`launch`'s consts, `gpu.launch`), so a block under `representation.graded` moves
# them; a pool worker imports its own copy and takes the parent's through `parallel.run_many`.
V_GRADED = 10.0
# The least a run spends under SPONTANEOUS before its stimuli (`baseline_ms`), so a trial
# begins at the network's operating point; `Spikes.t_ms` is negative during it.
BASELINE_MS = 1000.0
# Spontaneous rate in Hz per sensory family, (neurons column, value) -> Hz, each from a
# recording (physiology-sources.md "Baseline"); a central neuron gets no forced rate.
SPONTANEOUS = {
    ("class", "olfactory"): 10.7,  # Dweck and Carlson 2023 Fig 2D, the 32 ORN classes' mean
    ("class", "gustatory"): 1.5,  # Dweck and Carlson 2023 Fig 2B, 2E, labellar GRNs
    ("type", "TRN_VP2"): 37.0,  # Budelli 2019, arista hot cells at 25 C
}
# The rate per ORN type, Dweck and Carlson 2023 Fig 2D with Hallem's `sfr` for the four types it
# lacks (build_spontaneous.py); a type without a row keeps the class mean above.
SPONTANEOUS_TABLE = f"{DATA}/spontaneous.parquet"
# The ORN synapse's two release resources: K's fast one on Kazama and Wilson 2008's own prep
# (`operating.kazama_synapse`) with Nagel 2015's slow one; A and B Nagel's Fig 2d and Supp Fig 5.
ORN_SYNAPSE = {
    "K": (0.2243, 3507.5, 0.09, 629.0),
    "A": (0.23, 1006.0, 0.09, 629.0),
    "B": (0.23, 1006.0, 0.0073, 33247.0),
}
# Presynaptic depression per family, (column, value) -> (release, tau_rec ms, release2, tau_rec2),
# `x` riding the fast route and `x2` the slow one; other families take Params' with no `x2`.
DEPRESSION = {("class", "olfactory"): ORN_SYNAPSE["K"]}
# The slow excitatory conductance `gs`'s decay in ms per postsynaptic family, fed by a positive
# slow-route weight at E_E: Nagel 2015's refit tau_g for the PN (inhibition-by-receptor.md "15a").
GS = {("class", "ALPN"): 80.0}
TAU_GS = 80.0
# The fast synaptic decay in ms per postsynaptic family, `ge` and `gi` alike: Nagel 2015's tau_g
# for the PN's nicotinic current, the faster exponential of the IMI EPSC; others take Params'.
TAU_S = {("class", "ALPN"): 9.3}
# The GABA-A decay in ms per postsynaptic family where a source or an experiment names one; a
# family without a row keeps its TAU_S value, so `gi` decays as `ge` does (antennal-lobe.md).
TAU_I: dict[tuple, float] = {}
# The share of a first ORN spike's charge the slow, curare-resistant component carries, Nagel
# 2015 Fig 2f's curare remainder (build_nagel.py); `orn_shares` turns it into increment shares.
ORN_SLOW_CHARGE = 0.198
# The gain the network runs at (reflexes.PARAMS, 1/2 of 9e's physiological 0.1130) and the
# ORN-to-PN route's own: Kazama's 6.19 mV EPSP on the PN's 9.3 ms decay (`operating.print_pins`).
NETWORK_GAIN = 0.0565
ORN_PN_GAIN = 0.07844


def orn_shares(tau_s: float | None = None) -> tuple[float, float]:
    """The ORN-to-PN row of ROUTES: the fast and slow shares that put the route at ORN_PN_GAIN."""
    # A charge share is not an increment share: on decays tau_s and GS's the slow increment b
    # carries b GS of charge against (1 - b) tau_s, solved for ORN_SLOW_CHARGE at the PN's tau_s.
    q, tau_gs = ORN_SLOW_CHARGE, GS[("class", "ALPN")]
    tau_s = TAU_S[("class", "ALPN")] if tau_s is None else tau_s
    b = q * tau_s / (q * tau_s + (1 - q) * tau_gs)
    scale = ORN_PN_GAIN / NETWORK_GAIN
    return scale * (1 - b), scale * b


# The operating point per family from one study in one frame, junction potential uncorrected:
# rest, threshold, reset (mV), tau_m (ms); None takes `Params`' (inhibition-by-receptor.md).
JUNCTION_MV = 13.0  # mV, Gouwens and Wilson 2009's solutions; a corrected study shifts by it
THRESHOLD_ABOVE_REST = 20.0  # mV, a family with a rest and no threshold sits this far above it
_KC = {
    # Chen 2026 Fig 3, ex vivo, corrected: rest, the ramp threshold and the constant of a -1 pA
    # step, n 11, 7 and 25 per class; Groschner 2018's in vivo constants, 190 and 118, agree.
    "a/b": (-65.0 + JUNCTION_MV, -33.0 + JUNCTION_MV, -65.0 + JUNCTION_MV, 187.0),
    "a'/b'": (-55.0 + JUNCTION_MV, -45.0 + JUNCTION_MV, -55.0 + JUNCTION_MV, 130.0),
    "g": (-61.0 + JUNCTION_MV, -21.0 + JUNCTION_MV, -61.0 + JUNCTION_MV, 127.0),
}
FAMILIES = {  # sightline-ok: 26 - the three KC classes share one row each
    **{("type", t): _KC["a/b"] for t in ("KCab-c", "KCab-m", "KCab-p", "KCab-s")},
    **{("type", t): _KC["a'/b'"] for t in ("KCa'b'-ap1", "KCa'b'-ap2", "KCa'b'-m")},
    **{("type", t): _KC["g"] for t in ("KCg-d", "KCg-m", "KCg-s1", "KCg-s2", "KCg-s3", "KCg-s4")},
    # Gouwens and Wilson 2009, in vivo, corrected: rest under ORN input -57.8 +- 1.5 (n 12), the
    # assumed threshold -40, Table 1's median R_m C_m 21.6 ms (inhibition-by-receptor.md "15a").
    ("class", "ALPN"): (-57.8 + JUNCTION_MV, -40.0 + JUNCTION_MV, -57.8 + JUNCTION_MV, 21.6),
    # Wilson and Laurent 2005, in vivo, uncorrected: held at -55 to -60 to match the
    # cell-attached rate, threshold -39 +- 1, n 10.
    ("class", "ALLN"): (-57.5, -39.0, -57.5, None),
    # Hafez 2023, ex vivo, corrected (13 mV stated): rest -56.7 +- 2.0, tau 16.06 +- 2.3, n 5.
    ("type", "MBON14"): (-56.7 + JUNCTION_MV, None, -56.7 + JUNCTION_MV, 16.06),
    # Currier 2020 Table 1, in vivo, uncorrected: rest -29.4 +- 1.5, n 4.
    ("type", "EPG"): (-29.4, None, -29.4, None),
    # constants alone: Moreno-Sanchez 2024's passive fit of the GF, R_m 2,299 Ohm cm2 x C_m
    # 0.7 uF/cm2; Cuntz 2013 Table 3, HS, n 14.
    ("type", "DNp01"): (None, None, None, 1.6),
    **{("type", t): (None, None, None, 4.9) for t in ("HSE", "HSN", "HSS")},
}
# The FAMILIES rows recorded in vivo under the spontaneous sensory drive: the rest is an output
# of that drive, so the leak is the rest minus the drive's steady depolarisation (`depolarisation`).
IN_VIVO = {("class", "ALPN"), ("class", "ALLN"), ("type", "EPG")}
# Graded cells: no threshold, one factor event per delay block.
GRADED = {("type", "APL"): 1.0}
# Recorded somatic input resistance in MOhm per family with its MaleCNS selector: read as its
# own R and R_X_N's anchor, all calibration (gain-wall.md "The resistance rule's anchor").
R_IN = {
    "GF": (("type", "DNp01"), 75.0),  # Lehnert 2013, 50 to 100, no n
    "PN DM1": (("type", "DM1_lPN"), 598.0),  # Gouwens and Wilson 2009, n 14
    # Inada 2017 Fig 2A: 10.9, 11.5 and 9.4 GOhm over a/b, a'/b' and g, no class difference
    # (p 0.30, n 24, 19, 33); Turner 2008 about 10 GOhm. One number for the class.
    "KC": (("class", "Kenyon_Cell"), 10000.0),
    "APL": (("type", "APL"), 120.0),  # Chen 2026 Fig S2B, the first whole-cell recording
    "T4": (("type", "T4a"), 5280.0),  # Groschner 2022, +- 0.12 GOhm
    "HS": (("type", "HSE"), 205.0),  # Cuntz 2013 Table 3, n 14
    "E-PG": (("type", "EPG"), 2300.0),  # Currier 2020 Table 1, n 4
    "P-EN1": (("type", "PEN_a(PEN1)"), 2520.0),  # Currier 2020, n 4
    "P-EN2": (("type", "PEN_b(PEN2)"), 3300.0),  # Currier 2020, n 6
    "MBON-a3": (("type", "MBON14"), 926.0),  # Hafez 2023, n 5
    "DNp03": (("type", "DNp03"), 281.0),  # Croke 2026, n 3
    "LN": (("class", "ALLN"), 2000.0),  # Wilson and Laurent 2005, 1 to 4 GOhm, n 7
}
# Effective transmission per (pre family, post family): the fraction of an edge's conductance on
# the fast route and on the slow GABA-B one; other edges are (1, 0), a null reads its own edges.
ELN = (("class", "ALLN"), ("nt", "acetylcholine"))  # the cholinergic antennal-lobe local neurons
ROUTES = {
    # KC axons carry no nicotinic receptor (Manoim 2022): no fast excitation; the anatomy stays.
    (("class", "Kenyon_Cell"), ("class", "Kenyon_Cell")): (0.0, 0.0),
    # eLN-to-PN is electrical (Yaksi and Wilson 2010: Cd2+ and mecamylamine leave it, shakB2 ends
    # it, n 37); eLN-to-eLN is Huang 2010's, mechanism unstated: zero, open in routes.py.
    (ELN, ("class", "ALPN")): (0.0, 0.0),
    (ELN, ELN): (0.0, 0.0),
    # The ORN synapse at its own gain, the fast component on ge and the slow one on gs (15a);
    # ORN-to-LN edges stay (1, 0): no EPSP pins them.
    (("class", "olfactory"), ("class", "ALPN")): orn_shares(),
}
# The GABA-B rows a mechanism adds to ROUTES (operating.py, 9b): the slow route's share of a
# spike's increment per postsynaptic family, the recording's protocol through the model (9e).
GABA_B_ROUTES = {
    # Wilson and Laurent 2005's pulse: picrotoxin blocks 46 +- 5% of the peak, n 14; the slow
    # component's 5.9 mV needs 0.24 nS at 563 ms, the fast's 8.2 nS at the PN's 9.3 ms.
    (("nt", "gaba"), ("class", "ALPN")): (1 - 0.0283987, 0.0283987),
    (("nt", "gaba"), ("class", "ALLN")): (1 - 7.40543e-05, 7.40543e-05),  # 98 +- 3%, n 6
    # Inada 2017's light, Fig 5C: picrotoxin leaves 0.61 of APL's dip, both antagonists 0.26, n 10,
    # solved at his -60 mV hold with the class's own reversal, E_I_FAMILY (kc-reversal.md).
    (("nt", "gaba"), ("class", "Kenyon_Cell")): (1 - 0.00831522, 0.00831522),
    # A forced ORN terminal has no fast route to read (Root 2008): its LN input is all slow.
    (("nt", "gaba"), ("class", "olfactory")): (0.0, 1.0),
}
# The slow route's decay in ms per postsynaptic family, one exponential per recorded trace
# (build_receptors.py); LNs, the ORN terminal and every other family take the PN's, TAU_GB.
GABA_B = {("class", "ALPN"): 563.0, ("class", "Kenyon_Cell"): 279.6}
TAU_GB = 563.0
# Where gb divides release instead of shunting the membrane, at the row's strength, and gs
# multiplies the transmitted event: ORN axon terminals carry the GABA-B receptor (Root 2008), and
# a forced terminal's spikes are the raster's anyway.
PRESYNAPTIC = {("class", "olfactory"): 1.0}
# nS per unit gain of terminal gb at which release halves, x / (1 + gb / (PRE_HALF gain)): the
# median terminal's slow conductance under the LN rest rate, Nagel 2015's division (`pre_half`).
PRE_HALF = 9.712


@dataclass(frozen=True)
class Params:
    gain: float
    inh_ratio: float = 1.0  # inhibitory conductances scale by gain * inh_ratio
    dt: float = 0.1  # ms
    # The operating point of the families FAMILIES does not read: Shiu's rest and reset, the
    # threshold THRESHOLD_ABOVE_REST above the rest, Shiu's membrane constant.
    v_rest: float = -52.0  # mV
    v_th: float = -52.0 + THRESHOLD_ABOVE_REST
    v_reset: float = -52.0
    tau_m: float = 20.0  # ms
    tau_s: float = 5.0
    refractory: float = 2.2
    delay: float = 1.8
    # Refractory neurons hold v with the conductances decaying, and "drop" the input that lands
    # meanwhile (Brian2's `unless refractory` gate on the synaptic write) or "accumulate" it.
    refractory_input: str = "drop"
    # The release resource a spike carries, x_i, for the families DEPRESSION does not name.
    release: float = 0.0
    tau_rec: float = 1000.0  # ms
    # The controller's fixed point the thresholds come from, a tag `operating.fixed_point`
    # registers per wiring in OPERATING (9c); None reads FAMILIES and the defaults.
    operating: str | None = None

    def steps(self, ms: float) -> int:
        return round(ms / self.dt)

    def force_rate(self) -> float:
        """The Hz at which a step's forcing probability is exactly 1: one spike per step."""
        return 1000 / self.dt


# A controller's landed threshold distances in mV above rest per neuron, named by tag, wiring
# and gain (`operating_name`), written by operating.fixed_point to OPERATING_DIR, loaded on use.
OPERATING_DIR = f"{DATA}/operating/"
OPERATING: dict[str, np.ndarray] = {}
# Recording interventions by bodyId; thresholds and the other cells keep their native frame.
HOLDS: dict[int, float] = {}


@dataclass(frozen=True)
class Stimulus:
    """Poisson spikes or an excitatory light conductance during [t0_ms, t1_ms)."""

    neurons: np.ndarray
    rate_hz: float | np.ndarray  # one rate, or one per ms from t0_ms
    t0_ms: float
    t1_ms: float
    scale: np.ndarray | None = None  # factor on the rate per neuron of `neurons`; 1 when None
    # A forced cell is a terminal whose spikes are the raster's, unless `driven`: an optogenetic
    # drive on a central cell, which keeps its threshold and its refractory period.
    driven: bool = False
    # (cells, t0_ms, t1_ms) windows this stimulus is silent in, cut from one draw so a paired
    # run keeps its raster: the background under a stimulus on the same cell (`background`).
    cut: tuple[tuple[np.ndarray, float, float], ...] = ()
    conductance_ns: float | None = None  # light at E_E; no forced spikes or terminal override
    inhibitory: bool = False  # conductance at the cell's E_I instead of E_E

    def rate_per_step(self, dt: float) -> np.ndarray:
        """Rate at each step of [t0_ms, t1_ms), read from the per-ms array by integer ms."""
        steps = round(self.t1_ms / dt) - round(self.t0_ms / dt)
        rate = np.atleast_1d(np.asarray(self.rate_hz, float))
        ms = np.arange(steps) * round(dt * 1000) // 1000
        return rate[np.minimum(ms, rate.size - 1)]


class Job(NamedTuple):
    """One `run` call as data; `probe` names the neurons whose voltage the trial records."""

    c: Connectome
    p: Params
    duration_ms: float
    stimuli: Sequence[Stimulus]
    seed: int
    probe: Sequence[int] = ()


@dataclass(frozen=True)
class Spikes:
    t_ms: np.ndarray  # from minus the run's baseline (`baseline_ms`); the stimuli start at 0
    neuron: np.ndarray
    n: int
    # A run past a cap keeps the records to that time and is censored: its counts are lower
    # bounds, never infinite. Callers read the flag; a censored gate trial fails the candidate.
    censored: bool = False
    v: np.ndarray | None = None  # (probes, trial steps) mV, the probed neurons from 0 ms
    # (probes, 4, trial steps) nS: ge, gi, gs and gb beside v, a clamp current at any hold
    g: np.ndarray | None = None
    # A run recorded for some cells: t_ms and neuron hold only `recorded`'s spikes, `counts`
    # every cell's over `span`, the trial's [start, end) on t_ms's clock. None: every cell recorded.
    counts: np.ndarray | None = None
    recorded: np.ndarray | None = None
    span: tuple[float, float] = (0.0, 0.0)

    def _window(self, t0: float, t1: float) -> np.ndarray:
        return (self.t_ms >= t0) & (self.t_ms < t1)

    def _covered(self, sel: np.ndarray | None) -> bool:
        return self.recorded is None or (sel is not None and bool(self.recorded[sel].all()))

    def count(self, sel: np.ndarray, t0: float, t1: float) -> int:
        if not self._covered(sel):
            if t0 > self.span[0] or t1 < self.span[1]:
                raise ValueError("a window over unrecorded cells needs the whole trial")
            return int(self.counts[sel].sum())
        member = np.zeros(self.n, bool)
        member[sel] = True
        return int((self._window(t0, t1) & member[self.neuron]).sum())

    def rate(self, sel: np.ndarray, t0: float, t1: float) -> float:
        """Mean firing rate in Hz per neuron of `sel` over [t0, t1) ms."""
        return self.count(sel, t0, t1) / max(len(sel), 1) / ((t1 - t0) / 1000)

    def active_fraction(self, t0: float, t1: float, sel: np.ndarray | None = None) -> float:
        """Fraction of `sel` (everyone when None) with a spike in [t0, t1)."""
        if not self._covered(sel):
            raise ValueError("cells outside the run's record")
        nrn = self.neuron[self._window(t0, t1)]
        if sel is None:
            return np.unique(nrn).size / self.n
        member = np.zeros(self.n, bool)
        member[sel] = True
        return np.unique(nrn[member[nrn]]).size / max(len(sel), 1)

    def first(self, i: int) -> float:
        """Time in ms of neuron i's first spike, inf if it never fires."""
        if not self._covered(np.array([i])):
            raise ValueError("a cell outside the run's record")
        t = self.t_ms[self.neuron == i]
        return float(t.min()) if t.size else np.inf


def clamp_current(g: np.ndarray, hold_mv: float, e_i: float | None = None) -> np.ndarray:
    """pA, inward negative: a probe's (ge, gi, gs, gb) held at `hold_mv`, a voltage clamp's read."""
    # `e_i` is the probed cell's own reversal (`rules["e_i"]`), the network's where None.
    ge, gi, gs, gb = g
    e_i = E_I if e_i is None else e_i
    return -((ge + gs) * (E_E - hold_mv) + gi * (e_i - hold_mv) + gb * (E_K - hold_mv))


# A family key is one (column, value) pair or a tuple of pairs, a conjunction; a table's rows
# apply from the broadest column to the narrowest, so a type row wins over its class's.
SPECIFICITY = ("superclass", "nt", "class", "type")


def _terms(key: tuple) -> tuple[tuple[str, str], ...]:
    return key if isinstance(key[0], tuple) else (key,)


def _rank(key: tuple) -> tuple[int, int]:
    terms = _terms(key)
    return max(SPECIFICITY.index(col) if col in SPECIFICITY else -1 for col, _ in terms), len(terms)


_equal: dict[int, dict[tuple, np.ndarray]] = {}  # neurons identity -> (column, value) -> bool column


def _column_is(neurons: pd.DataFrame, column: str, value: object) -> np.ndarray:
    if id(neurons) not in _equal:
        _equal[id(neurons)] = {}
        weakref.finalize(neurons, _equal.pop, id(neurons), None)
    seen = _equal[id(neurons)]
    if (column, value) not in seen:
        hit = (neurons[column] == value).to_numpy(bool, na_value=False) if column in neurons else np.zeros(len(neurons), bool)
        hit.setflags(write=False)
        seen[column, value] = hit
    return seen[column, value]


def family(c: Connectome, key: tuple) -> np.ndarray:
    """Bool per neuron: every term of `key` holds (a column absent from the table matches none)."""
    mask = np.ones(c.n, bool)
    for column, value in _terms(key):
        mask &= _column_is(c.neurons, column, value)
    return mask


def by_family(c: Connectome, table: dict[tuple, float], default: float) -> np.ndarray:
    """Per neuron, the table's value for its family, `default` elsewhere, by SPECIFICITY."""
    out = np.full(c.n, float(default))
    for key, number in sorted(table.items(), key=lambda kv: _rank(kv[0])):
        out[family(c, key)] = number
    return out


_spontaneous_rows: dict[tuple, float] | None = None


def spontaneous_rows() -> dict[tuple, float]:
    """SPONTANEOUS_TABLE's per-type rates as family rows, read once; none without the file."""
    global _spontaneous_rows  # noqa: PLW0603 - one read per process
    if _spontaneous_rows is None:
        path = Path(SPONTANEOUS_TABLE)
        table = pd.read_parquet(path) if path.exists() else pd.DataFrame({"type": [], "hz": []})
        rows = zip(table.type, table.hz, strict=True)
        _spontaneous_rows = {("type", t): float(hz) for t, hz in rows}
    return _spontaneous_rows


_spontaneous: dict[int, tuple[tuple, np.ndarray]] = {}  # graph identity -> (its tables, its rates)


def spontaneous(c: Connectome) -> np.ndarray:
    """Spontaneous rate in Hz per neuron: its type's row, else its family's, 0 for a central one.
    Built once per graph and tables: every run's raster reads it, and the per-type rows match
    thousands of types against every cell."""
    # A `spontaneous_hz` column on the neurons table overrides a cell's rate where it is not
    # nan: the EPSP probe's ORN, silent so its resources start full.
    key = (repr(SPONTANEOUS), id(spontaneous_rows()), id(c.neurons))
    if id(c) not in _spontaneous or _spontaneous[id(c)][0] != key:
        if id(c) not in _spontaneous:
            weakref.finalize(c, _spontaneous.pop, id(c), None)
        out = by_family(c, SPONTANEOUS | spontaneous_rows(), 0.0)
        if "spontaneous_hz" in c.neurons:
            own = c.neurons.spontaneous_hz.to_numpy(float)
            out = np.where(np.isnan(own), out, own)
        out.setflags(write=False)  # shared by every caller
        _spontaneous[id(c)] = key, out
    return _spontaneous[id(c)][1]


_terminal: dict[int, np.ndarray] = {}  # graph identity -> its terminal mask, built once


def terminals(c: Connectome) -> np.ndarray:
    """Bool per neuron: a cell the run forces, whose own inputs never fire it."""
    # A sensory neuron's spikes come from its receptor: every sensory superclass is a terminal
    # at its SPONTANEOUS rate where one is recorded and silent otherwise (TRAPS.md).
    if id(c) not in _terminal:
        sensory = c.neurons.get("superclass")
        mask = spontaneous(c) > 0
        if sensory is not None:
            mask |= sensory.fillna("").str.contains("sensory").to_numpy()
        _terminal[id(c)] = mask
        weakref.finalize(c, _terminal.pop, id(c), None)
    return _terminal[id(c)]


def depression(c: Connectome, p: Params) -> tuple[np.ndarray, ...]:
    """Per neuron, release, tau_rec, release2 and tau_rec2: DEPRESSION's family or `p`'s."""
    defaults = (p.release, p.tau_rec, 0.0, p.tau_rec)
    return tuple(
        by_family(c, {k: v[j] for k, v in DEPRESSION.items()}, default)
        for j, default in enumerate(defaults)
    )


def steady_release(c: Connectome, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """Per neuron, the mean of each resource under its spontaneous rate: a run's starting x, x2."""
    # A Poisson sender at r spikes per ms depleting by `release` and recovering over tau_rec
    # sits at 1 / (1 + release r tau_rec) in the mean, the state the baseline would settle to.
    hz = spontaneous(c) / 1000
    release, tau_rec, release2, tau_rec2 = depression(c, p)
    return 1 / (1 + release * hz * tau_rec), 1 / (1 + release2 * hz * tau_rec2)


def resistance(c: Connectome) -> np.ndarray:
    """Input resistance in GOhm per neuron: R_IN's recording for its families, else R_X_N / N;
    a graph carrying its own rule table (`rules`) reads its own."""
    if hasattr(c, "rule_values"):
        return rules(c, None)["r"]
    out = by_family(c, {key: mohm / 1000 for key, mohm in R_IN.values()}, np.nan)
    rule = np.isnan(out)
    out[rule] = R_X_N / np.maximum(c.in_synapses[rule], 1.0)  # a cell without inputs never matters
    return out


def r_x_n(c: Connectome) -> tuple[float, float, list[str]]:
    """The geometric mean of R x N over R_IN's families in `c`, its RMS log10 error, a line each."""
    names, product, lines = [], [], []
    for name, (key, mohm) in R_IN.items():
        idx = np.flatnonzero(by_family(c, {key: 1.0}, 0.0))
        if idx.size:
            n_syn = float(np.median(c.in_synapses[idx]))
            names.append(name)
            product.append(mohm / 1000 * n_syn)
            lines.append(f"  {name:8s} {mohm:8.0f} MOhm at {n_syn:8.0f} input synapses, R x N "
                         f"{product[-1]:5.2f} GOhm.syn")  # fmt: skip
    log10 = np.log10(product)
    mean = float(10 ** log10.mean())
    return mean, float(np.sqrt(((log10 - np.log10(mean)) ** 2).mean())), lines


def operating_name(c: Connectome, p: Params) -> str:
    """The fixed point `p.operating` names on this wiring at this gain."""
    graph = c.reference if p.operating and p.operating.startswith("20-") else c
    return f"{p.operating}-{graph.key}-g{p.gain:.4f}"


def depolarisation(c: Connectome, p: Params) -> np.ndarray:
    """Per neuron of IN_VIVO, the mV the forced senders' mean conductance holds it above rest."""
    # Mean field: a sender at r Hz with steady release x adds r x g tau of conductance on each
    # route, and the kernel's update settles at the leak plus R sum g (E - v); solved at v = rest.
    hz = spontaneous(c) / 1000
    x0, x20 = steady_release(c, p)
    senders = np.flatnonzero((hz > 0) & ~c.modulatory)
    sel, pre = c.out_edges(senders), np.repeat(senders, np.diff(c.ptr)[senders])
    fast, slow = (_scaled(w[sel], p) for w in routed(c))
    per_ms, per_ms2 = (hz * x0)[pre], (hz * x20)[pre]  # spikes per ms times x
    post = c.post[sel]
    tau_s, tau_i = fast_decays(c, p)
    ge = np.bincount(post, np.maximum(fast, 0) * per_ms, c.n) * tau_s
    gi = np.bincount(post, np.maximum(-fast, 0) * per_ms, c.n) * tau_i
    gs = np.bincount(post, np.maximum(slow, 0) * per_ms2, c.n) * by_family(c, GS, TAU_GS)
    gb = np.bincount(post, np.maximum(-slow, 0) * per_ms2, c.n) * by_family(c, GABA_B, TAU_GB)
    rest = by_family(c, {k: row[0] for k, row in FAMILIES.items() if row[0] is not None}, np.nan)
    e_i = by_family(c, E_I_FAMILY, E_I)
    dv = resistance(c) * ((ge + gs) * (E_E - rest) + gi * (e_i - rest) + gb * (E_K - rest))
    return np.where(family_mask(c, IN_VIVO), dv, 0.0)


def fast_decays(c: Connectome, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """Per neuron, the decay in ms of `ge` and of `gi`: TAU_S, and TAU_I where it names one."""
    tau_s = by_family(c, TAU_S, p.tau_s)
    tau_i = by_family(c, TAU_I, np.nan)
    return tau_s, np.where(np.isnan(tau_i), tau_s, tau_i)


def family_mask(c: Connectome, keys: set[tuple]) -> np.ndarray:
    return by_family(c, dict.fromkeys(keys, 1.0), 0.0) > 0


_leaks: dict[int, tuple[str, dict[Params, np.ndarray]]] = {}


def reference_leak(c: Connectome, p: Params) -> np.ndarray:
    """The cell's leak solved on its reference wiring, retained through acute interventions."""
    ref = c.reference
    tables = (FAMILIES, IN_VIVO, SPONTANEOUS, spontaneous_rows(), DEPRESSION, R_IN, ROUTES, GS,
              GABA_B, TAU_S, TAU_I, E_E, E_I, E_I_FAMILY, E_K, G_SYN, R_X_N, TAU_GS, TAU_GB,
              SPECIFICITY)  # fmt: skip
    key = repr(tables)
    if id(ref) not in _leaks:
        weakref.finalize(ref, _leaks.pop, id(ref), None)
    if id(ref) not in _leaks or _leaks[id(ref)][0] != key:
        _leaks[id(ref)] = key, {}
    values = _leaks[id(ref)][1]
    if p not in values:
        table = {k: row[0] for k, row in FAMILIES.items() if row[0] is not None}
        values[p] = by_family(ref, table, p.v_rest) - depolarisation(ref, p)
    return values[p][c.reference_rows]


def operating_point(c: Connectome, p: Params) -> tuple[np.ndarray, ...]:
    """Per neuron, leak, threshold, reset and membrane constant: FAMILIES' read or `p`'s, or a
    graph's own rule table where it carries one."""
    if hasattr(c, "rule_values"):
        t = rules(c, p)
        return t["v_rest"], t["v_th"], t["v_reset"], p.dt / t["dt_tau"]
    # The leak is the recorded rest for every family but IN_VIVO's, whose rest is an output of
    # the spontaneous drive; the threshold and the reset sit on the recorded rest either way.
    columns = []
    for k, default in enumerate((p.v_rest, p.v_th, p.v_reset, p.tau_m)):
        table = {key: row[k] for key, row in FAMILIES.items() if row[k] is not None}
        columns.append(by_family(c, table, np.nan))
        columns[-1][np.isnan(columns[-1])] = default
    rest, v_th, reset, tau_m = columns
    read = family_mask(c, {key for key, row in FAMILIES.items() if row[0] is not None})
    no_threshold = family_mask(c, {key for key, row in FAMILIES.items() if row[1] is None})
    v_th = np.where(read & no_threshold, rest + THRESHOLD_ABOVE_REST, v_th)
    return reference_leak(c, p), v_th, reset, tau_m


def rules(c: Connectome, p: Params) -> dict[str, np.ndarray]:
    """Every per-neuron array the kernels read, in the GPU table's field order."""
    if hasattr(c, "rule_values"):
        return dict(zip(c.rule_names, c.rule_values.T, strict=True))
    release, tau_rec, release2, tau_rec2 = depression(c, p)
    rest, v_th, reset, tau_m = operating_point(c, p)
    if p.operating is not None:
        name = operating_name(c, p)
        if name not in OPERATING:
            OPERATING[name] = np.load(f"{OPERATING_DIR}{name}.npy")
        distances = OPERATING[name]
        reference = p.operating.startswith("20-")
        if distances.shape != (c.reference.n if reference else c.n,):
            raise ValueError(f"{name}: threshold table does not match the reference graph")
        d = distances[c.reference_rows] if reference else distances
        native_rest = by_family(c, {k: f[0] for k, f in FAMILIES.items() if f[0] is not None},
                                p.v_rest)
        v_th = np.where(np.isfinite(d), native_rest + d, v_th)
    if HOLDS:
        held = c.neurons.bodyId.map(HOLDS).to_numpy(float)
        rest = np.where(np.isfinite(held), held, rest)
    if "held_mv" in c.neurons:
        held = c.neurons.held_mv.to_numpy(float)
        rest = np.where(np.isfinite(held), held, rest)
    x0, x20 = steady_release(c, p)
    tau_s, tau_i = fast_decays(c, p)
    return {
        "r": resistance(c),
        "v_th": v_th,
        "am": np.exp(-p.dt / tau_m),
        "dt_tau": p.dt / tau_m,
        "release": release,
        "ad": np.exp(-p.dt / tau_rec),
        "graded": by_family(c, GRADED, 0.0),
        "agb": np.exp(-p.dt / by_family(c, GABA_B, TAU_GB)),
        "presyn": by_family(c, PRESYNAPTIC, 0.0),
        "v_rest": rest,
        "v_reset": reset,
        "release2": release2,
        "ad2": np.exp(-p.dt / tau_rec2),
        "ags": np.exp(-p.dt / by_family(c, GS, TAU_GS)),
        "x0": x0,
        "x20": x20,
        "ag": np.exp(-p.dt / tau_s),
        "e_i": by_family(c, E_I_FAMILY, E_I),
        "agi": np.exp(-p.dt / tau_i),
        # spike-frequency adaptation: R x dg each spike adds to the cell's own gb (slow K+ at E_K,
        # decaying with agb); 0 everywhere unless a model sets it
        "adapt": np.zeros(c.n),
        # synaptic efficacy: a factor on every event the cell transmits, its depletion unchanged
        "gain": np.ones(c.n),
    }


def baseline_ms(c: Connectome, p: Params) -> float:
    """Five times the slowest postsynaptic time constant a run reads, at least BASELINE_MS."""
    # The resources start at their steady state (`steady_release`), so their recovery constants
    # cost nothing; m is step 10's. The slow decays count only where a route feeds them.
    slow = [p.tau_m, p.tau_s, *TAU_S.values(), *TAU_I.values()]
    slow += [f[3] for f in FAMILIES.values() if f[3]]
    inhibitory, excitatory = slow_routes(c)
    if inhibitory:
        slow += [TAU_GB, *GABA_B.values()]
    if excitatory:
        slow += [TAU_GS, *GS.values()]
    return max(BASELINE_MS, 5 * max(slow))


def forced(
    c: Connectome, stimuli: Sequence[Stimulus], duration_ms: float, baseline: float
) -> tuple[list[Stimulus], float]:
    """The run's stimulus list on kernel time and its length: `baseline` ms, then `stimuli`."""
    total = baseline + duration_ms
    shifted = [replace(s, t0_ms=s.t0_ms + baseline, t1_ms=s.t1_ms + baseline) for s in stimuli]
    return background(spontaneous(c), shifted, total) + shifted, total


def background(hz: np.ndarray, stimuli: Sequence[Stimulus], total: float) -> list[Stimulus]:
    """SPONTANEOUS as one constant-rate stimulus over [0, total), cut under `stimuli`'s cells."""
    # A forced rate is the cell's rate: an ORN driven at 100 Hz does not add its 10.7 Hz on top.
    idx = np.flatnonzero(hz).astype(np.int32)
    if not idx.size:
        return []
    cut = []
    for s in stimuli:
        if s.conductance_ns is not None:
            continue
        cells = np.intersect1d(np.asarray(s.neurons, np.int32), idx)
        if cells.size:
            cut.append((cells, s.t0_ms, s.t1_ms))
    return [Stimulus(idx, 1.0, 0.0, total, hz[idx], cut=tuple(cut))]


_HOST_INPUT_BYTES = 256 << 20  # return idle VRAM before host input arrays share Windows commit


def input_bytes(stimuli: Sequence[Stimulus], steps: int, replicas: int = 1) -> int:
    """Host CSR per replica and shared light traces, counting each driven cell once."""
    driven = {int(i) for s in stimuli if s.conductance_ns is not None for i in s.neurons}
    return 8 * ((steps + 1) * replicas + len(driven) * steps)


def drive(stimuli: Sequence[Stimulus], steps: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Light conductance in nS, stored only for lit cells: (cells, cells x steps)."""
    lights = [s for s in stimuli if s.conductance_ns is not None]
    idx = np.unique(np.concatenate([np.asarray(s.neurons, np.int32) for s in lights])) if lights \
        else np.empty(0, np.int32)  # fmt: skip
    g = np.zeros((idx.size, steps))
    for s in lights:
        if not np.isfinite(s.conductance_ns) or s.conductance_ns < 0:
            msg = "light conductance must be finite and nonnegative"
            raise ValueError(msg)
        a, b = max(round(s.t0_ms / dt), 0), min(round(s.t1_ms / dt), steps)
        if b <= a:
            continue
        scale = np.ones(len(s.neurons)) if s.scale is None else np.asarray(s.scale)
        if not np.isfinite(scale).all() or (scale < 0).any():
            msg = "light scale must be finite and nonnegative"
            raise ValueError(msg)
        rows = np.searchsorted(idx, s.neurons)
        sign = -1 if s.inhibitory else 1
        if (g[rows, a:b] * sign < 0).any():
            raise ValueError("opposite conductance drives overlap on the same cell")
        g[rows, a:b] += sign * s.conductance_ns * scale[:, None]
    return idx, g


SPARSE = 0.05  # a per-step probability under this draws counts then positions, else every step
_RASTER_BYTES = 32 << 20  # random values, probabilities and mask per dense draw


def _sparse(
    rng: np.random.Generator, prob: np.ndarray, steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Each neuron's binomial spike count at distinct steps, collisions redrawn."""
    counts = rng.binomial(steps, prob)
    keys = np.empty(0, np.int64)
    while (short := counts - np.bincount(keys // steps, minlength=prob.size)).sum() > 0:
        k = np.repeat(np.arange(prob.size, dtype=np.int64), short)
        keys = np.unique(np.concatenate((keys, k * steps + rng.integers(0, steps, short.sum()))))
    return keys % steps, keys // steps


def _raster(
    n: int, stimuli: Sequence[Stimulus], steps: int, dt: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forced spikes as a CSR over steps, plus the mask of stimulated neurons."""
    # A constant rate takes the sparse draw (the spontaneous drive is 4,000 cells over a whole
    # run), a per-ms array the dense one; a neuron spikes once per step, so duplicates go.
    rng = np.random.default_rng(seed)
    stimulated = np.zeros(n, bool)
    step, nrn = [np.empty(0, np.int64)], [np.empty(0, np.int32)]
    for s in stimuli:
        if s.conductance_ns is not None:
            continue
        neurons = np.asarray(s.neurons, np.int32)
        if not neurons.size:
            continue
        if not s.driven:
            stimulated[neurons] = True
        a, b = round(s.t0_ms / dt), min(round(s.t1_ms / dt), steps)
        if b <= a:  # a window outside the run draws nothing, as `drive`'s does
            continue
        rate = s.rate_per_step(dt)[: b - a]
        scale = np.ones(neurons.size) if s.scale is None else np.asarray(s.scale, float)
        constant = np.ptp(rate) == 0
        prob = rate[:1, None] * (dt / 1000) * scale[None, :]
        if constant and prob.max() < SPARSE:
            hit_t, hit_k = _sparse(rng, prob[0], b - a)
        else:
            hits = []
            chunk = max(1, _RASTER_BYTES // (17 * neurons.size))
            for start in range(0, b-a, chunk):
                stop = min(start+chunk, b-a)
                threshold = prob if constant else rate[start:stop, None] * (dt/1000) * scale[None, :]
                times, cells = np.nonzero(rng.random((stop-start, neurons.size)) < threshold)
                hits.append((times+start, cells))
            hit_t, hit_k = (np.concatenate(items) for items in zip(*hits, strict=True))
        keep = np.ones(hit_t.size, bool)
        for cells, t0, t1 in s.cut:  # the draw is the same; the window's hits go
            inside = (hit_t + a >= round(t0 / dt)) & (hit_t + a < round(t1 / dt))
            keep &= ~(inside & np.isin(neurons[hit_k], cells))
        step.append(hit_t[keep] + a)
        nrn.append(neurons[hit_k[keep]])
    key = np.unique(np.concatenate(step) * n + np.concatenate(nrn))
    step, nrn = key // n, (key % n).astype(np.int32)
    ptr = np.concatenate(([0], np.cumsum(np.bincount(step, minlength=steps))))
    return ptr.astype(np.int64), nrn, stimulated


_routed: dict[int, tuple] = {}  # graph identity -> (the ROUTES it was built under, its weights)


def routed(c: Connectome) -> tuple[np.ndarray, np.ndarray]:
    """Per edge, the graph's weight on the fast route and on the slow one (ROUTES), float32."""
    # Cached per graph and ROUTES: the arrays are the GPU's upload keys, a rewired null gets
    # its own, and a pool worker's Graph carries its parent's.
    if hasattr(c, "w_slow"):
        return c.weight, c.w_slow
    key = tuple(sorted(ROUTES.items(), key=repr))
    if id(c) not in _routed or _routed[id(c)][0] != key:
        fast, slow = np.ones(c.post.size, np.float32), np.zeros(c.post.size, np.float32)
        for (src, dst), (on_fast, on_slow) in ROUTES.items():
            edges = c.out_edges(np.flatnonzero(family(c, src)))
            hit = edges[family(c, dst)[c.post[edges]]]
            fast[hit], slow[hit] = on_fast, on_slow
        if id(c) not in _routed:
            weakref.finalize(c, _routed.pop, id(c), None)
        slow = c.weight * slow
        signs = bool(slow.size) and bool(slow.min() < 0), bool(slow.size) and bool(slow.max() > 0)
        _routed[id(c)] = key, (c.weight * fast, slow), signs
    return _routed[id(c)][1]


def slow_routes(c: Connectome) -> tuple[bool, bool]:
    """Whether any edge feeds the slow inhibitory route (gb) and the slow excitatory one (gs)."""
    if hasattr(c, "w_slow"):
        return bool((c.w_slow < 0).any()), bool((c.w_slow > 0).any())
    routed(c)
    return _routed[id(c)][2]


def conductances(
    c: Connectome, p: Params, plastic: tuple[np.ndarray, np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Per edge and route, the signed nS a spike adds: weight x gain x G_SYN, x inh_ratio if inh."""
    # A run's efficacy (`Run.plastic`) multiplies the fast route's float32 weight before the
    # gain, one float32 product, the order kernel.cu keeps so the f64 parity holds.
    fast, slow = routed(c)
    if plastic is not None:
        edges, factor = plastic
        fast = fast.copy()
        fast[edges] = fast[edges] * np.asarray(factor, np.float32)
    return _scaled(fast, p), _scaled(slow, p)


def _scaled(w: np.ndarray, p: Params) -> np.ndarray:
    return w * (p.gain * G_SYN) * np.where(w < 0, p.inh_ratio, 1.0)


class Run(NamedTuple):
    """One kernel call as data: the forced raster over `steps`, the trial start, the probes."""

    p: Params
    steps: int
    trial0: int  # the trial's first step; `Spikes.t_ms` is 0 there and `v` starts there
    force_ptr: np.ndarray  # CSR over steps into force_nrn (`_raster`)
    force_nrn: np.ndarray
    stimulated: np.ndarray  # bool per neuron: forced, so a terminal
    probe: np.ndarray
    drive_idx: np.ndarray | None = None
    drive_g: np.ndarray | None = None  # nS, (driven cells, steps), at E_E
    # (edges, factor): a float32 efficacy on those edges' fast weight, the session's rule's
    plastic: tuple[np.ndarray, np.ndarray] | None = None
    # The GPU's form: no host raster or drive (force_ptr None), the forced stimulus list on kernel
    # time and the seed it is drawn from on the device (`inputs.draw`)
    stimuli: tuple = ()
    seed: int = 0


@dataclass
class State:
    """The CPU kernel's state between launches: the cells, the resources and the delay ring."""

    v: np.ndarray
    ge: np.ndarray
    gi: np.ndarray
    gs: np.ndarray
    gb: np.ndarray
    m: np.ndarray
    pending: np.ndarray
    pending_b: np.ndarray
    pending_s: np.ndarray
    x: np.ndarray
    x2: np.ndarray
    ref: np.ndarray
    queue: np.ndarray  # (ring, n) senders per slot, with the two factors each event carries
    queue_x: np.ndarray
    queue_x2: np.ndarray
    qn: np.ndarray
    # kernel steps run so far: the ring's phase and the delay blocks' (`step0`); -1 after a
    # censored launch, which stopped early, so no launch continues it
    step: int

    def copy(self) -> State:
        return State(*(a.copy() for a in self.__dict__.values() if isinstance(a, np.ndarray)),
                     self.step)  # fmt: skip


def prepare(  # noqa: PLR0913 - a Job's fields
    c: Connectome, p: Params, stimuli: Sequence[Stimulus], duration_ms: float, seed: int,
    probe: Sequence[int] = (),
) -> Run:  # fmt: skip
    """A job as the kernel sees it: the baseline prepended, the raster drawn with `seed`."""
    baseline = baseline_ms(c, p)
    stimuli, total = forced(c, stimuli, duration_ms, baseline)
    steps = p.steps(total)
    force_ptr, force_nrn, stimulated = _raster(c.n, stimuli, steps, p.dt, seed)
    return Run(p, steps, p.steps(baseline), force_ptr, force_nrn, stimulated,
               np.asarray(probe, np.int32), *drive(stimuli, steps, p.dt))  # fmt: skip


def spec(  # noqa: PLR0913 - a Job's fields
    c: Connectome, p: Params, stimuli: Sequence[Stimulus], duration_ms: float, seed: int,
    probe: Sequence[int] = (),
) -> Run:  # fmt: skip
    """A job as the GPU takes it: the baseline prepended, its raster and lights left to the device."""
    baseline = baseline_ms(c, p)
    stimuli, total = forced(c, stimuli, duration_ms, baseline)
    return Run(p, p.steps(total), p.steps(baseline), None, None, None, np.asarray(probe, np.int32),
               stimuli=tuple(stimuli), seed=seed)  # fmt: skip


def run(  # noqa: PLR0913 - the graph, its params, the trial and what to record
    c: Connectome, p: Params, duration_ms: float, *, stimuli: Sequence[Stimulus] = (),
    seed: int = 0, probe: Sequence[int] = (),
) -> Spikes:  # fmt: skip
    """`duration_ms` of `stimuli` after the baseline, on this process's kernel."""
    spikes, _ = launch(c, prepare(c, p, stimuli, duration_ms, seed, probe))
    return spikes


def simulate(  # noqa: PLR0913 - the graph, its params, the forced list and what to record
    c: Connectome, p: Params, stimuli: Sequence[Stimulus], total_ms: float, baseline: float,
    seed: int, probe: Sequence[int] = (), v_graded: float | None = None,
) -> Spikes:  # fmt: skip
    """The kernel over `total_ms` of kernel time under `stimuli`, the trial `baseline` ms in."""
    steps = p.steps(total_ms)
    force_ptr, force_nrn, stimulated = _raster(c.n, stimuli, steps, p.dt, seed)
    run_ = Run(p, steps, p.steps(baseline), force_ptr, force_nrn, stimulated,
               np.asarray(probe, np.int32), *drive(stimuli, steps, p.dt))  # fmt: skip
    return launch(c, run_, v_graded=v_graded)[0]


def new_state(c: Connectome, p: Params) -> State:
    """Every cell at its rest with its resources at their steady state, the ring empty."""
    table = rules(c, p)
    n, ring = c.n, p.steps(p.delay) + 1
    zeros = lambda: np.zeros(n)  # noqa: E731 - a local alias
    return State(
        table["v_rest"].copy(), zeros(), zeros(), zeros(), zeros(), zeros(),
        zeros(), zeros(), zeros(),
        table["x0"].copy(), table["x20"].copy(), np.zeros(n, np.int32),
        np.empty((ring, n), np.int32), np.empty((ring, n)), np.empty((ring, n)),
        np.zeros(ring, np.int32), 0,
    )  # fmt: skip


def launch(c: Connectome, run: Run, state: State | None = None, *,
           v_graded: float | None = None) -> tuple[Spikes, State]:  # fmt: skip
    """`run` from `state` (`new_state` when None) on this process's kernel; the state after.

    `v_graded` is this process's V_GRADED unless a pool worker carries its parent's.
    """
    p = run.p
    if getattr(c, "edge_x", None) is not None:
        msg = "edge_x (a fixed per-edge release factor) runs on the GPU only"
        raise NotImplementedError(msg)
    if p.refractory_input not in ("drop", "accumulate"):
        msg = f"refractory_input must be 'drop' or 'accumulate', got {p.refractory_input!r}"
        raise ValueError(msg)
    if state is not None and state.step < 0:
        msg = "a state after a censored launch cannot be continued"
        raise ValueError(msg)
    s = new_state(c, p) if state is None else state
    frozen = np.full(c.n, p.steps(p.refractory), np.int32)
    frozen[run.stimulated | (c.terminal if hasattr(c, "terminal") else terminals(c))] = 0
    consts = (E_E, np.exp(-p.dt / TAU_MOD), E_K, PRE_HALF * p.gain,
              V_GRADED if v_graded is None else float(v_graded))  # fmt: skip
    table = np.stack(list(rules(c, p).values()), 1)
    out_step, out_nrn = np.empty(SPIKE_CAP, np.int32), np.empty(SPIKE_CAP, np.int32)
    # nan, not empty: a censored run stops before its last step, so every sample it never
    # wrote must read as absent rather than as whatever the allocation held.
    v_out = np.full((run.probe.size, run.steps - run.trial0), np.nan)
    g_out = np.full((run.probe.size, 4, run.steps - run.trial0), np.nan)
    fast, slow = conductances(c, p, run.plastic)
    drive_col = np.full(c.n, -1, np.int32)
    if run.drive_idx is not None:
        drive_col[run.drive_idx] = np.arange(run.drive_idx.size)
    drive_g = np.empty((0, run.steps)) if run.drive_g is None else run.drive_g
    nsp = _kernel(
        c.ptr, c.post, fast, slow, c.modulatory, consts, table, frozen, p.steps(p.delay),
        p.refractory_input == "accumulate", run.force_ptr, run.force_nrn, run.steps, out_step,
        out_nrn, run.probe, run.trial0, v_out, g_out, s.v, s.ge, s.gi, s.gs, s.gb, s.m,
        s.pending, s.pending_b, s.pending_s, s.x, s.x2,
        s.ref, s.queue, s.queue_x, s.queue_x2, s.qn, s.step, drive_col, drive_g,
    )  # fmt: skip
    censored = nsp > SPIKE_CAP
    s.step = -1 if censored else s.step + run.steps  # a censored state stopped early: dead
    kept = min(nsp, SPIKE_CAP)
    return Spikes(
        (out_step[:kept] - run.trial0) * p.dt,
        out_nrn[:kept].copy(),
        c.n,
        censored,
        v_out if run.probe.size else None,
        g_out if run.probe.size else None,
    ), s


# The kernels take flat arrays and a constants tuple, which numba compiles well. The table's
# columns are `rules`' keys in order, agi last, and cuda/batch.h's `Field` enum names the same.


@njit(parallel=True, cache=True)
def _integrate(  # noqa: PLR0913 - numba takes flat arrays
    v, ge, gi, gs, gb, m, x, x2, ref, frozen, consts, table, scratch, cnt, spk,
    drive_col, drive_g, t,
):  # fmt: skip
    """One exponential-Euler step, conductances frozen; returns the threshold crossings."""
    # A forced cell (frozen 0) is a terminal whose spikes are the raster's: its inputs move its
    # voltage, and nothing else, so a 49 GOhm ORN terminal cannot fire on a cholinergic LN.
    e_e, amod, e_k = consts[0], consts[1], consts[2]
    n = v.size
    chunk = (n + CHUNKS - 1) // CHUNKS
    for ci in prange(CHUNKS):
        lo = ci * chunk
        k = 0
        for i in range(lo, min(lo + chunk, n)):
            x[i] = 1.0 - (1.0 - x[i]) * table[i, 5]  # the release resources recover every step
            x2[i] = 1.0 - (1.0 - x2[i]) * table[i, 12]
            m[i] *= amod
            # The slow routes enter the step at its start and decay after it, as ge and gi do
            # (Brian2's exponential Euler), but frozen or not.
            gb_now, gs_now = gb[i], gs[i]
            gb[i] *= table[i, 7]
            gs[i] *= table[i, 13]
            ag, agi = table[i, 16], table[i, 18]  # the cell's family's (TAU_S, TAU_I)
            if ref[i] > 0:  # ref counts steps until integration resumes; v held while > 0 after
                ref[i] -= 1
                if ref[i] > 0:
                    ge[i] *= ag  # a receptor decays whatever the cell does
                    gi[i] *= agi
                    continue
            r = table[i, 0]
            light = drive_g[drive_col[i], t] if drive_col[i] >= 0 else 0.0
            ge_now, gi_now = ge[i] + max(light, 0.0), gi[i] + max(-light, 0.0)
            total = r * (ge_now + gi_now + gb_now + gs_now)
            v_inf = (
                table[i, 9] + r * ((ge_now + gs_now) * e_e + gi_now * table[i, 17] + gb_now * e_k)
            ) / (1.0 + total)
            vi = v_inf + (v[i] - v_inf) * table[i, 2] * np.exp(-table[i, 3] * total)
            ge[i] *= ag
            gi[i] *= agi
            v[i] = vi
            if vi > table[i, 1] and table[i, 6] == 0.0 and frozen[i] > 0:
                scratch[lo + k] = i
                k += 1
        cnt[ci] = k
    ns = 0
    for ci in range(CHUNKS):
        for q in range(cnt[ci]):
            spk[ns] = scratch[ci * chunk + q]
            ns += 1
    return ns


@njit(cache=True)
def _deliver(  # noqa: PLR0913 - numba takes flat arrays
    ptr, post, w, w_slow, modulatory, ge, gi, pending, pending_b, pending_s, ref, accumulate,
    senders, factors, factors2,
):  # fmt: skip
    """Add each event's conductances to ge, gi, the pending modulatory or slow-route inputs."""
    # The slow routes are metabotropic: they land whatever the target's refractory state, at the
    # block's end, as the modulatory input does; a negative slow weight feeds gb, a positive gs.
    for q in range(senders.size):
        i, f, f2 = senders[q], factors[q], factors2[q]
        for e in range(ptr[i], ptr[i + 1]):
            j = post[e]
            if w_slow[e] < 0.0:
                pending_b[j] -= w_slow[e] * f2
            elif w_slow[e] > 0.0:
                pending_s[j] += w_slow[e] * f2
            if modulatory[i]:
                pending[j] += w[e] * f
            elif accumulate or ref[j] == 0:
                if w[e] < 0:
                    gi[j] -= w[e] * f
                else:
                    ge[j] += w[e] * f


@njit(cache=True)
def _kernel(  # noqa: PLR0912, PLR0913, PLR0915, C901 - numba takes flat arrays; one kernel, one loop
    ptr, post, w, w_slow, modulatory, consts, table, frozen, delay, accumulate, force_ptr,
    force_nrn, steps, out_step, out_nrn, probe, trial0, v_out, g_out, v, ge, gi, gs, gb, m,
    pending, pending_b, pending_s, x, x2, ref,
    queue, queue_x, queue_x2, qn, step0, drive_col, drive_g,
):  # fmt: skip
    """Brian2's step order on kernel time step0 + t: integrate, threshold, deliver, reset."""
    # A spike at step k holds v for steps k+1 .. k+R-1 (R = refractory/dt) with g decaying; without
    # accumulate the input landing then is dropped, Brian2's `unless refractory` on the write.
    pre_half, v_graded = consts[3], consts[4]  # a launch argument: a compiled global is frozen
    n = frozen.size
    scratch, spk = np.empty(n, np.int32), np.empty(n, np.int32)
    crossed = np.zeros(n, np.bool_)
    cnt = np.zeros(CHUNKS, np.int32)
    graded = np.flatnonzero(table[:, 6])
    ring = delay + 1
    nsp = 0
    for t in range(steps):
        if nsp > out_step.size:  # over SPIKE_CAP: the run is censored here, so stop paying
            return nsp
        ns = _integrate(v, ge, gi, gs, gb, m, x, x2, ref, frozen, consts, table, scratch, cnt, spk,
                        drive_col, drive_g, t)  # fmt: skip
        for q in range(ns):
            crossed[spk[q]] = True
        for q in range(force_ptr[t], force_ptr[t + 1]):
            i = force_nrn[q]
            if not crossed[i]:  # a driven cell forced on its crossing step is one event (kernel.cu)
                spk[ns] = i
                ns += 1
        for q in range(ns):
            crossed[spk[q]] = False
        if t >= trial0:  # the probes read after the step's decay, before its deliveries
            for q in range(probe.size):
                i = probe[q]
                v_out[q, t - trial0] = v[i]
                g_out[q, 0, t - trial0] = ge[i]
                g_out[q, 1, t - trial0] = gi[i]
                g_out[q, 2, t - trial0] = gs[i]
                g_out[q, 3, t - trial0] = gb[i]
        now = step0 + t
        fut = (now + delay) % ring
        if now % delay == 0:
            for q in range(graded.size):
                i = graded[q]
                queue[fut, qn[fut]] = i
                queue_x[fut, qn[fut]] = max(v[i] - table[i, 9], 0.0) / v_graded
                queue_x2[fut, qn[fut]] = queue_x[fut, qn[fut]]
                qn[fut] += 1
        # The reset precedes this step's delivery: a spiking cell is refractory to the input
        # landing on its spike step, as Brian2's thresholder marks it before the synapses run.
        for q in range(ns):
            i = spk[q]
            v[i] = table[i, 10]  # the reset leaves ge and gi: a spike closes no receptor
            ref[i] = frozen[i]
            queue[fut, qn[fut]] = i
            # A terminal's gb, at the field's strength, divides its release probability (PRESYNAPTIC):
            # each component carries less and depletes less, Nagel 2015's division of the rate. Its
            # gs multiplies the event alone, as efficacy does, so the resource stays in [0, 1].
            f, up = 1.0, 1.0
            if table[i, 8] > 0.0:
                f, up = 1.0 / (1.0 + table[i, 8] * gb[i] / pre_half), 1.0 + gs[i] / pre_half
            queue_x[fut, qn[fut]] = x[i] * f * up * table[i, 20]  # efficacy scales the event, not the depletion
            queue_x2[fut, qn[fut]] = x2[i] * f * up * table[i, 20]
            x[i] *= 1.0 - table[i, 4] * f
            x2[i] *= 1.0 - table[i, 11] * f
            gb[i] += table[i, 19] / table[i, 0]  # adapt over r: the spike's own slow K+ conductance
            qn[fut] += 1
            if nsp < out_step.size:
                out_step[nsp] = t
                out_nrn[nsp] = i
            nsp += 1
        slot = now % ring
        _deliver(
            ptr, post, w, w_slow, modulatory, ge, gi, pending, pending_b, pending_s, ref,
            accumulate, queue[slot, : qn[slot]], queue_x[slot, : qn[slot]],
            queue_x2[slot, : qn[slot]],
        )  # fmt: skip
        qn[slot] = 0
        if (now + 1) % delay == 0:
            for i in range(n):
                m[i] += pending[i]
                pending[i] = 0.0
                gb[i] += pending_b[i]
                pending_b[i] = 0.0
                gs[i] += pending_s[i]
                pending_s[i] = 0.0
    return nsp
