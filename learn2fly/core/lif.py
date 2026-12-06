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

# The model's tables live in learn2fly/model.py; lif reads them under the same names.
from learn2fly import model as _model  # noqa: E402
from learn2fly.model import (  # noqa: E402, F401 - re-exported: the kernels and experiments read lif.X
    _KC, ALPN_G_SOMA, ALPN_R_MAX, ALPN_R_TRUNK, BASELINE_MS, CONDUCTION_DELAY, DEPRESSION, E_E,
    E_I, E_I_FAMILY, E_K, ELN, FACILITATION, FAMILIES, G_SYN, GABA_B, GABA_B_ROUTES, GAP, GPCR,
    GRADED, GRADED_V0, GS, IH, IN_VIVO, JUNCTION_MV, NETWORK_GAIN, NOISE, ORN_PN_GAIN,
    ORN_SLOW_CHARGE, ORN_SYNAPSE, PRE_HALF, PRESYNAPTIC, R_AX, R_IN, R_X_N, ROUTES, SOMA_SYN,
    SPONTANEOUS, TAU_GB, TAU_GS, TAU_I, TAU_S, THRESHOLD_ABOVE_REST, V_GRADED,
)

TAU_MOD = 1000.0  # ms, the modulatory state m's decay; nothing reads m
SPONTANEOUS_TABLE = f"{DATA}/{_model.SPONTANEOUS_TABLE}"
T_REF_C = 25.0  # reference temperature (C) for poikilothermic Q10 scaling
TAU_CA = 200.0  # default intracellular [Ca2+] decay constant (ms)
TAU_ATP = 500.0  # default metabolic energy recovery constant (ms)

# Optional biophysical tables read safely from learn2fly/model.py with neutral defaults so
# existing model.py keeps working unchanged until wired in.
GPCR_HALF: dict[tuple, float] = getattr(_model, "GPCR_HALF", {})
CO_TRANSMISSION: dict[tuple, float | tuple[float, ...]] = getattr(_model, "CO_TRANSMISSION", {})
INTRACELLULAR_CA: dict[tuple, tuple[float, ...] | dict[str, float]] = getattr(_model, "INTRACELLULAR_CA", {})
CA_CHANNELS: dict[tuple, tuple[float, ...] | dict[str, float]] = getattr(_model, "CA_CHANNELS", {})
V_CHANNELS: dict[tuple, float | tuple[float, ...] | dict[str, float]] = getattr(_model, "V_CHANNELS", {})
RECEPTOR_KINETICS: dict[tuple, str | dict[str, float] | tuple] = getattr(_model, "RECEPTOR_KINETICS", {})
DESENSITIZATION: dict[tuple, float] = getattr(_model, "DESENSITIZATION", {})
STOCHASTIC_RELEASE: dict[tuple, float | tuple[float, float] | dict[str, float]] = getattr(_model, "STOCHASTIC_RELEASE", {})
GLIAL_UPTAKE: dict[tuple, float | tuple[float, ...] | dict[str, float]] = getattr(_model, "GLIAL_UPTAKE", {})
GLIAL_MODULATION: dict[tuple, float | tuple[float, ...]] = getattr(_model, "GLIAL_MODULATION", {})
GLIAL_ROUTES: dict[tuple, float] = getattr(_model, "GLIAL_ROUTES", {})
ION_HOMEOSTASIS: dict[tuple, tuple[float, float] | dict[str, float]] = getattr(_model, "ION_HOMEOSTASIS", {})
TEMPERATURE_C: float = float(getattr(_model, "TEMPERATURE_C", T_REF_C))
Q10: float | dict[str, float] = getattr(_model, "Q10", 2.0)
ENERGY_BUDGET: dict[tuple, float | tuple[float, ...] | dict[str, float]] = getattr(_model, "ENERGY_BUDGET", {})
HOMEOSTASIS: dict[tuple, float | tuple[float, ...]] = getattr(_model, "HOMEOSTASIS", {})
ATTENTION: dict[tuple, float] = getattr(_model, "ATTENTION", {})

RECEPTOR_PRESETS: dict[str, dict[str, float]] = {
    "nAChR_fast": {"tau_e": 4.0},
    "nAChR_slow": {"tau_e": 9.3},
    "Rdl": {"tau_i": 10.0, "e_i": -65.0},
    "GluCl": {"tau_i": 15.0, "e_i": -70.0},
    "HisCl1": {"tau_i": 6.0, "e_i": -75.0},
    "ort": {"tau_i": 3.5, "e_i": -75.0},
    "mAChR_A": {"tau_gs": 120.0},
    "mAChR_B": {"tau_gb": 400.0},
    "GABA_B": {"tau_gb": 563.0},
}


def orn_shares(tau_s: float | None = None) -> tuple[float, float]:
    """`model.orn_shares` at lif's tables as they stand: a context may have moved the PN's gain."""
    alpn = ("class", "ALPN")
    return _model.orn_shares(TAU_S[alpn] if tau_s is None else tau_s, GS[alpn], ORN_PN_GAIN,
                             NETWORK_GAIN, ORN_SLOW_CHARGE)  # fmt: skip


@dataclass(frozen=True)
class Params:
    gain: float
    inh_ratio: float = 1.0  # inhibitory conductances scale by gain * inh_ratio
    dt: float = _model.DT  # ms
    # The operating point of the families FAMILIES does not read (model.py).
    v_rest: float = _model.V_REST  # mV
    v_th: float = _model.V_REST + _model.THRESHOLD_ABOVE_REST
    v_reset: float = _model.V_REST
    tau_m: float = _model.TAU_M  # ms
    tau_s: float = _model.TAU_SYN
    refractory: float = _model.REFRACTORY
    delay: float = _model.DELAY
    # Refractory neurons hold v with the conductances decaying, and "drop" the input that lands
    # meanwhile (Brian2's `unless refractory` gate on the synaptic write) or "accumulate" it.
    refractory_input: str = "drop"
    # The release resource a spike carries, x_i, for the families DEPRESSION does not name.
    release: float = 0.0
    tau_rec: float = 1000.0  # ms
    # The controller's fixed point the thresholds come from, a tag `operating.fixed_point`
    # registers per wiring in OPERATING (9c); None reads FAMILIES and the defaults.
    operating: str | None = None
    # Poikilothermic temperature (C, None reads TEMPERATURE_C), BBB Nernst ion shifts (mV),
    # and salience-gated attentional gain multiplier (0 = unattended, 1 = full ATTENTION).
    temperature_c: float | None = None
    dk_mv: float = 0.0
    dcl_mv: float = 0.0
    attention: float = 1.0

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
    # at its SPONTANEOUS rate where one is recorded and silent otherwise.
    if id(c) not in _terminal:
        sensory = c.neurons.get("superclass")
        mask = spontaneous(c) > 0
        if sensory is not None:
            mask |= sensory.fillna("").str.contains("sensory").to_numpy()
        _terminal[id(c)] = mask
        weakref.finalize(c, _terminal.pop, id(c), None)
    return _terminal[id(c)]


def _temp_c(p: Params) -> float:
    return TEMPERATURE_C if p.temperature_c is None else float(p.temperature_c)


def _tau_scale(p: Params, kind: str) -> float:
    """Poikilothermic Q10 time-constant multiplier relative to 25.0 C (exact 1.0 at 25.0 C)."""
    t_c = _temp_c(p)
    if t_c == T_REF_C:
        return 1.0
    q10 = float(Q10.get(kind, Q10.get("default", 2.0))) if isinstance(Q10, dict) else float(Q10)
    return q10 ** (-(t_c - T_REF_C) / 10.0)


def _receptor_table(field: str) -> dict[tuple, float]:
    """Extract per-family overrides for `field` (tau_e, tau_i, tau_gs, tau_gb, e_i) from RECEPTOR_KINETICS."""
    if not RECEPTOR_KINETICS:
        return {}
    cols = ("tau_e", "tau_i", "tau_gs", "tau_gb", "e_i")
    idx = cols.index(field)
    out: dict[tuple, float] = {}
    for key, spec in RECEPTOR_KINETICS.items():
        d = RECEPTOR_PRESETS[spec] if isinstance(spec, str) else spec
        if isinstance(d, dict):
            val = d.get(field, d.get("tau_s") if field == "tau_e" else None)
            if val is not None:
                out[key] = float(val)
        elif isinstance(d, (tuple, list)) and idx < len(d) and d[idx] is not None:
            out[key] = float(d[idx])
    return out


def _glial_uptake(c: Connectome) -> tuple[np.ndarray, np.ndarray]:
    """Per-neuron astrocytic clearance multipliers (k_i, k_gb) scaling effective tau_i / tau_gb."""
    k_i, k_gb = np.ones(c.n), np.ones(c.n)
    if not GLIAL_UPTAKE:
        return k_i, k_gb
    for key, spec in sorted(GLIAL_UPTAKE.items(), key=lambda kv: _rank(kv[0])):
        m = family(c, key)
        if isinstance(spec, dict):
            gat = float(spec.get("gat", 1.0))
            eaat1 = float(spec.get("eaat1", 1.0))
            k_i[m] = float(spec.get("tau_i", 1.0)) * gat * eaat1
            k_gb[m] = float(spec.get("tau_gb", 1.0)) * gat
        elif isinstance(spec, (tuple, list)):
            k_i[m] = float(spec[0])
            k_gb[m] = float(spec[1]) if len(spec) > 1 else float(spec[0])
        else:
            k_i[m] = k_gb[m] = float(spec)
    return k_i, k_gb


def _slow_decays(c: Connectome, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """Per neuron, the decay in ms of `gs` and of `gb`, with receptor, glial and Q10 scaling."""
    tau_gs = by_family(c, GS | _receptor_table("tau_gs"), TAU_GS)
    tau_gb = by_family(c, GABA_B | _receptor_table("tau_gb"), TAU_GB)
    if GLIAL_UPTAKE:
        _, k_gb = _glial_uptake(c)
        tau_gb = tau_gb / k_gb
    s_gs, s_gb = _tau_scale(p, "tau_gs"), _tau_scale(p, "tau_gb")
    if s_gs != 1.0:
        tau_gs = tau_gs * s_gs
    if s_gb != 1.0:
        tau_gb = tau_gb * s_gb
    return tau_gs, tau_gb


def _reversals(c: Connectome, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """Per neuron, inhibitory reversal `e_i` and potassium reversal `e_k` with BBB ion shifts."""
    e_i = by_family(c, E_I_FAMILY | _receptor_table("e_i"), E_I)
    e_k = np.full(c.n, float(E_K))
    if ION_HOMEOSTASIS:
        for key, spec in sorted(ION_HOMEOSTASIS.items(), key=lambda kv: _rank(kv[0])):
            m = family(c, key)
            if isinstance(spec, dict):
                e_k[m] += float(spec.get("d_ek", spec.get("e_k", 0.0)))
                e_i[m] += float(spec.get("d_ei", spec.get("e_i", 0.0)))
            else:
                e_k[m] += float(spec[0])
                if len(spec) > 1:
                    e_i[m] += float(spec[1])
    if p.dk_mv != 0.0:
        e_k = e_k + p.dk_mv
    if p.dcl_mv != 0.0:
        e_i = e_i + p.dcl_mv
    return e_i, e_k


def _attention_gain(c: Connectome, p: Params) -> np.ndarray:
    """Per neuron, salience-gated attentional gain multiplier (1.0 when ATTENTION is empty)."""
    if not ATTENTION or p.attention == 0.0:
        return np.ones(c.n)
    att = by_family(c, ATTENTION, 1.0)
    return att if p.attention == 1.0 else 1.0 + p.attention * (att - 1.0)


def _ca_and_v_channels(c: Connectome, p: Params) -> tuple[np.ndarray, ...]:
    """Per neuron, intracellular [Ca2+] increment/decay, BK/SK conductance/half-max, and A-type K+."""
    ca_inc = np.zeros(c.n)
    tau_ca = np.full(c.n, TAU_CA)
    bk = np.zeros(c.n)
    ca_half = np.ones(c.n)
    ga = np.zeros(c.n)
    for key, spec in sorted(INTRACELLULAR_CA.items(), key=lambda kv: _rank(kv[0])):
        m = family(c, key)
        if isinstance(spec, dict):
            if "ca_inc" in spec:
                ca_inc[m] = float(spec["ca_inc"])
            if "tau_ca" in spec:
                tau_ca[m] = float(spec["tau_ca"])
            if "bk" in spec:
                bk[m] = float(spec["bk"])
            if "ca_half" in spec:
                ca_half[m] = float(spec["ca_half"])
        else:
            ca_inc[m] = float(spec[0])
            if len(spec) > 1:
                tau_ca[m] = float(spec[1])
            if len(spec) > 2:
                bk[m] = float(spec[2])
            if len(spec) > 3:
                ca_half[m] = float(spec[3])
    for key, spec in sorted(CA_CHANNELS.items(), key=lambda kv: _rank(kv[0])):
        m = family(c, key)
        if isinstance(spec, dict):
            if "bk" in spec:
                bk[m] = float(spec["bk"])
            if "ca_half" in spec:
                ca_half[m] = float(spec["ca_half"])
            if "ca_inc" in spec:
                ca_inc[m] = float(spec["ca_inc"])
            if "tau_ca" in spec:
                tau_ca[m] = float(spec["tau_ca"])
        elif len(spec) == 2:
            bk[m], ca_half[m] = float(spec[0]), float(spec[1])
        else:
            ca_inc[m], tau_ca[m], bk[m] = float(spec[0]), float(spec[1]), float(spec[2])
            if len(spec) > 3:
                ca_half[m] = float(spec[3])
        if (bk[m] > 0.0).any() and (ca_inc[m] == 0.0).any():
            ca_inc[m & (bk > 0.0) & (ca_inc == 0.0)] = 1.0
    for key, spec in sorted(V_CHANNELS.items(), key=lambda kv: _rank(kv[0])):
        m = family(c, key)
        if isinstance(spec, dict):
            if "g_a" in spec or "ga" in spec:
                ga[m] = float(spec.get("g_a", spec.get("ga", 0.0)))
            if "bk" in spec:
                bk[m] = float(spec["bk"])
            if "ca_half" in spec:
                ca_half[m] = float(spec["ca_half"])
            if "ca_inc" in spec:
                ca_inc[m] = float(spec["ca_inc"])
            if "tau_ca" in spec:
                tau_ca[m] = float(spec["tau_ca"])
        elif isinstance(spec, (tuple, list)):
            ga[m] = float(spec[0])
            if len(spec) > 1 and spec[1] is not None:
                bk[m] = float(spec[1])
            if len(spec) > 2 and spec[2] is not None:
                ca_half[m] = float(spec[2])
        else:
            ga[m] = float(spec)
    s_ca = _tau_scale(p, "tau_ca")
    if s_ca != 1.0:
        tau_ca = tau_ca * s_ca
    return ca_inc, np.exp(-p.dt / tau_ca), bk, ca_half, ga


def _stochastic_release(c: Connectome) -> tuple[np.ndarray, np.ndarray]:
    """Per neuron, vesicular release probability `p_rel` (0..1) and quantal jitter `q_sigma`."""
    p_rel, q_sigma = np.ones(c.n), np.zeros(c.n)
    if not STOCHASTIC_RELEASE:
        return p_rel, q_sigma
    for key, spec in sorted(STOCHASTIC_RELEASE.items(), key=lambda kv: _rank(kv[0])):
        m = family(c, key)
        if isinstance(spec, dict):
            p_rel[m] = float(spec.get("p_rel", 1.0))
            q_sigma[m] = float(spec.get("sigma", spec.get("q_sigma", 0.0)))
        elif isinstance(spec, (tuple, list)):
            p_rel[m] = float(spec[0])
            q_sigma[m] = float(spec[1]) if len(spec) > 1 else 0.0
        else:
            q_sigma[m] = float(spec)
    return p_rel, q_sigma


def _energy_budget(c: Connectome, p: Params) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per neuron, metabolic spike cost `e_cost`, recovery `a_atp`, and K_ATP conductance `g_katp`."""
    e_cost = np.zeros(c.n)
    tau_atp = np.full(c.n, TAU_ATP)
    g_katp = np.zeros(c.n)
    if ENERGY_BUDGET:
        for key, spec in sorted(ENERGY_BUDGET.items(), key=lambda kv: _rank(kv[0])):
            m = family(c, key)
            if isinstance(spec, dict):
                e_cost[m] = float(spec.get("e_cost", 0.0))
                tau_atp[m] = float(spec.get("tau_atp", TAU_ATP))
                g_katp[m] = float(spec.get("g_katp", 0.0))
            elif isinstance(spec, (tuple, list)):
                e_cost[m] = float(spec[0])
                if len(spec) > 1:
                    tau_atp[m] = float(spec[1])
                if len(spec) > 2:
                    g_katp[m] = float(spec[2])
            else:
                e_cost[m] = float(spec)
    s_rec = _tau_scale(p, "tau_rec")
    if s_rec != 1.0:
        tau_atp = tau_atp * s_rec
    return e_cost, np.exp(-p.dt / tau_atp), g_katp


def depression(c: Connectome, p: Params) -> tuple[np.ndarray, ...]:
    """Per neuron, release, tau_rec, release2 and tau_rec2: DEPRESSION, CO_TRANSMISSION, and Q10."""
    defaults = (p.release, p.tau_rec, 0.0, p.tau_rec)
    release, tau_rec, release2, tau_rec2 = (
        by_family(c, {k: v[j] for k, v in DEPRESSION.items()}, default)
        for j, default in enumerate(defaults)
    )
    if CO_TRANSMISSION:
        for key, spec in sorted(CO_TRANSMISSION.items(), key=lambda kv: _rank(kv[0])):
            m = family(c, key)
            if isinstance(spec, (tuple, list)):
                release2[m] = float(spec[0])
                tau_rec2[m] = float(spec[1]) if len(spec) > 1 else 2000.0
            else:
                release2[m], tau_rec2[m] = float(spec), 2000.0
    s_rec = _tau_scale(p, "tau_rec")
    if s_rec != 1.0:
        tau_rec = tau_rec * s_rec
        tau_rec2 = tau_rec2 * s_rec
    return release, tau_rec, release2, tau_rec2


def steady_release(c: Connectome, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """Per neuron, the mean of each resource under its spontaneous rate: a run's starting x, x2."""
    # A Poisson sender at r spikes per ms depleting by `release` and recovering over tau_rec
    # sits at 1 / (1 + release r tau_rec) in the mean, the state the baseline would settle to.
    hz = spontaneous(c) / 1000
    release, tau_rec, release2, tau_rec2 = depression(c, p)
    return 1 / (1 + release * hz * tau_rec), 1 / (1 + release2 * hz * tau_rec2)


def resistance(c: Connectome) -> np.ndarray:
    """Input resistance in GOhm per neuron: R_IN's recording for its families, else
    R_X_N / (N + SOMA_SYN), with uniglomerular ALPNs capped at ALPN_R_MAX; a graph carrying its
    own rule table (`rules`) reads its own."""
    if hasattr(c, "rule_values"):
        return rules(c, None)["r"]
    out = by_family(c, {key: mohm / 1000 for key, mohm in R_IN.values()}, np.nan)
    rule = np.isnan(out)
    out[rule] = R_X_N / (np.maximum(c.in_synapses[rule], 1.0) + SOMA_SYN)
    alpn = family(c, ("class", "ALPN")) & rule
    if ("class", "ALPN") in R_AX and R_AX[("class", "ALPN")] > 0:
        gd = np.maximum(c.in_synapses[alpn], 1.0) / R_X_N
        out[alpn] = np.minimum(1.0 / (ALPN_G_SOMA + gd / (1.0 + ALPN_R_TRUNK * gd)), ALPN_R_MAX)
    else:
        out[alpn] = np.minimum(out[alpn], ALPN_R_MAX)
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
    att = _attention_gain(c, p)
    senders = np.flatnonzero((hz > 0) & ~c.modulatory)
    sel, pre = c.out_edges(senders), np.repeat(senders, np.diff(c.ptr)[senders])
    fast, slow = (_scaled(w[sel], p) for w in routed(c))
    per_ms, per_ms2 = (hz * x0 * att)[pre], (hz * x20 * att)[pre]  # spikes per ms times x
    post = c.post[sel]
    tau_s, tau_i = fast_decays(c, p)
    tau_gs, tau_gb = _slow_decays(c, p)
    ge = np.bincount(post, np.maximum(fast, 0) * per_ms, c.n) * tau_s
    gi = np.bincount(post, np.maximum(-fast, 0) * per_ms, c.n) * tau_i
    gs = np.bincount(post, np.maximum(slow, 0) * per_ms2, c.n) * tau_gs
    gb = np.bincount(post, np.maximum(-slow, 0) * per_ms2, c.n) * tau_gb
    rest = by_family(c, {k: row[0] for k, row in FAMILIES.items() if row[0] is not None}, np.nan)
    e_i, e_k = _reversals(c, p)
    desens = by_family(c, DESENSITIZATION, 0.0)
    ge_d = np.where(desens > 0.0, ge / (1.0 + desens * ge), ge)
    gpcr = by_family(c, GPCR, 0.0)
    gpcr_k = by_family(c, GPCR_HALF, 0.0)
    gpcr_gain = np.where(
        gpcr_k > 0.0,
        1.0 + gpcr * gs / np.where(gpcr_k > 0.0, gpcr_k + gs, 1.0),
        1.0 + gpcr * gs,
    )
    ge_eff = np.where(gpcr > 0.0, ge_d * gpcr_gain, ge_d + gs)
    r_ax = by_family(c, R_AX, 0.0)
    inv_d = np.where(r_ax > 0.0, 1.0 / (1.0 + r_ax * (ge_eff + gi + gb)), 1.0)
    dv = resistance(c) * inv_d * (ge_eff * (E_E - rest) + gi * (e_i - rest) + gb * (e_k - rest))
    if GLIAL_MODULATION:
        g_ado = np.zeros(c.n)
        for key, spec in sorted(GLIAL_MODULATION.items(), key=lambda kv: _rank(kv[0])):
            g_ado[family(c, key)] = float(spec[0]) if isinstance(spec, (tuple, list)) else float(spec)
        dv = dv + resistance(c) * g_ado * (e_k - rest)
    return np.where(family_mask(c, IN_VIVO), dv, 0.0)


def fast_decays(c: Connectome, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """Per neuron, the decay in ms of `ge` and of `gi`: TAU_S/TAU_I, RECEPTOR_KINETICS, GLIAL_UPTAKE, Q10."""
    tau_s = by_family(c, TAU_S | _receptor_table("tau_e"), p.tau_s)
    tau_i = by_family(c, TAU_I | _receptor_table("tau_i"), np.nan)
    tau_i = np.where(np.isnan(tau_i), tau_s, tau_i)
    if GLIAL_UPTAKE:
        k_i, _ = _glial_uptake(c)
        tau_i = tau_i / k_i
    s_e, s_i = _tau_scale(p, "tau_e"), _tau_scale(p, "tau_i")
    if s_e != 1.0:
        tau_s = tau_s * s_e
    if s_i != 1.0:
        tau_i = tau_i * s_i
    return tau_s, tau_i


def family_mask(c: Connectome, keys: set[tuple]) -> np.ndarray:
    return by_family(c, dict.fromkeys(keys, 1.0), 0.0) > 0


_leaks: dict[int, tuple[str, dict[Params, np.ndarray]]] = {}


def reference_leak(c: Connectome, p: Params) -> np.ndarray:
    """The cell's leak solved on its reference wiring, retained through acute interventions."""
    ref = c.reference
    tables = (FAMILIES, IN_VIVO, SPONTANEOUS, spontaneous_rows(), DEPRESSION, CO_TRANSMISSION, R_IN,
              ROUTES, GLIAL_ROUTES, GLIAL_MODULATION, GS, GABA_B, TAU_S, TAU_I, RECEPTOR_KINETICS,
              GLIAL_UPTAKE, ION_HOMEOSTASIS, E_E, E_I, E_I_FAMILY, E_K, G_SYN, R_X_N, TAU_GS,
              TAU_GB, SPECIFICITY, R_AX, GPCR, GPCR_HALF, DESENSITIZATION, ATTENTION, TEMPERATURE_C,
              Q10)  # fmt: skip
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
    if "v_th_offset" in c.neurons:
        v_off = c.neurons.v_th_offset.to_numpy(float)
        v_th = np.where(np.isfinite(v_off), v_th + v_off, v_th)
    r = resistance(c)
    e_i, e_k = _reversals(c, p)
    adapt = np.zeros(c.n)
    g_ado = np.zeros(c.n)
    if GLIAL_MODULATION:
        for key, spec in sorted(GLIAL_MODULATION.items(), key=lambda kv: _rank(kv[0])):
            m = family(c, key)
            if isinstance(spec, (tuple, list)):
                g_ado[m] = float(spec[0])
                if len(spec) > 1:
                    adapt[m] += float(spec[1])
            else:
                g_ado[m] = float(spec)
    s_m = _tau_scale(p, "tau_m")
    if s_m != 1.0:
        tau_m = tau_m * s_m
    x0, x20 = steady_release(c, p)
    tau_s, tau_i = fast_decays(c, p)
    tau_gs, tau_gb = _slow_decays(c, p)
    am = np.exp(-p.dt / tau_m)
    ad2 = np.exp(-p.dt / tau_rec2)
    fac = by_family(c, {k: v[0] for k, v in FACILITATION.items()}, 0.0)
    fac_max = by_family(c, {k: v[1] for k, v in FACILITATION.items()}, 1.0)
    tau_fac = by_family(c, {k: v[2] for k, v in FACILITATION.items()}, p.tau_rec)
    s_rec = _tau_scale(p, "tau_rec")
    if s_rec != 1.0:
        tau_fac = tau_fac * s_rec
    has_fac = fac > 0
    if has_fac.any():
        hz = spontaneous(c) / 1000
        ad2 = np.where(has_fac, np.exp(-p.dt / tau_fac), ad2)
        x20 = np.where(has_fac, (1.0 + fac * hz * tau_fac * fac_max) / (1.0 + fac * hz * tau_fac), x20)
    sigma_v = by_family(c, NOISE, 0.0)
    noise_amp = np.where(sigma_v > 0, sigma_v * np.sqrt(3.0 * (1.0 + am) / np.maximum(1.0 - am, 1e-12)), 0.0)
    ih = by_family(c, IH, 0.0) * p.dt
    if s_m != 1.0:
        ih = ih / s_m
    ca_inc, aca, bk, ca_half, ga = _ca_and_v_channels(c, p)
    p_rel, q_sigma = _stochastic_release(c)
    e_cost, a_atp, g_katp = _energy_budget(c, p)
    return {
        "r": r,
        "v_th": v_th,
        "am": am,
        "dt_tau": p.dt / tau_m,
        "release": release,
        "ad": np.exp(-p.dt / tau_rec),
        "graded": by_family(c, GRADED, 0.0),
        "agb": np.exp(-p.dt / tau_gb),
        "presyn": by_family(c, PRESYNAPTIC, 0.0),
        "v_rest": rest,
        "v_reset": reset,
        "release2": release2,
        "ad2": ad2,
        "ags": np.exp(-p.dt / tau_gs),
        "x0": x0,
        "x20": x20,
        "ag": np.exp(-p.dt / tau_s),
        "e_i": e_i,
        "agi": np.exp(-p.dt / tau_i),
        # spike-frequency adaptation: R x dg each spike adds to the cell's own gb (slow K+ at E_K,
        # decaying with agb); 0 everywhere unless a model or GLIAL_MODULATION sets it
        "adapt": adapt,
        # synaptic efficacy: a factor on every event the cell transmits, its depletion unchanged
        "gain": _attention_gain(c, p),
        # dendritic axial resistance (GOhm), GPCR multiplicative gain (1/nS), short-term facilitation
        # (fac, fac_max on x2), Ih rebound (nS/mV per step), channel noise half-width (mV), graded v0
        "r_ax": by_family(c, R_AX, 0.0),
        "gpcr": by_family(c, GPCR, 0.0),
        "fac": fac,
        "fac_max": fac_max,
        "ih": ih,
        "noise": noise_amp,
        "graded_v0": by_family(c, GRADED_V0, 0.0),
        # saturating GPCR half-max (nS), receptor desensitization (1/nS), per-family E_K (mV),
        # intracellular [Ca2+] + BK/SK, A-type K+ (Shal/Shaker), stochastic release, metabolic energy
        "gpcr_k": by_family(c, GPCR_HALF, 0.0),
        "desens": by_family(c, DESENSITIZATION, 0.0),
        "e_k": e_k,
        "ca_inc": ca_inc,
        "aca": aca,
        "bk": bk,
        "ca_half": ca_half,
        "ga": ga,
        "p_rel": p_rel,
        "q_sigma": q_sigma,
        "e_cost": e_cost,
        "a_atp": a_atp,
        "g_katp": g_katp,
        "g_ado": g_ado,
    }


def baseline_ms(c: Connectome, p: Params) -> float:
    """Five times the slowest postsynaptic time constant a run reads, at least BASELINE_MS."""
    # The resources start at their steady state (`steady_release`), so their recovery constants
    # cost nothing; m is step 10's. The slow decays count only where a route feeds them.
    s_max = max(_tau_scale(p, k) for k in ("tau_m", "tau_e", "tau_i", "tau_gs", "tau_gb", "tau_ca"))
    slow = [p.tau_m, p.tau_s, *TAU_S.values(), *TAU_I.values(),
            *_receptor_table("tau_e").values(), *_receptor_table("tau_i").values()]
    slow += [f[3] for f in FAMILIES.values() if f[3]]
    inhibitory, excitatory = slow_routes(c)
    if inhibitory:
        slow += [TAU_GB, *GABA_B.values(), *_receptor_table("tau_gb").values()]
    if excitatory:
        slow += [TAU_GS, *GS.values(), *_receptor_table("tau_gs").values()]
    if GLIAL_UPTAKE:
        k_i, k_gb = _glial_uptake(c)
        min_k = float(min(k_i.min(initial=1.0), k_gb.min(initial=1.0)))
        if min_k > 0.0:
            s_max = max(s_max, s_max / min_k)
    return max(BASELINE_MS, 5 * max(slow) * s_max)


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


class _Draw(NamedTuple):  # what `inputs.draw` reads of a run
    stimuli: Sequence[Stimulus]
    seed: int
    steps: int


def _raster(
    n: int, stimuli: Sequence[Stimulus], steps: int, dt: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forced spikes as a CSR over steps, plus the mask of stimulated neurons: the GPU's own
    streams (`inputs.draw`), drawn on the CPU."""
    from learn2fly.core import inputs  # noqa: PLC0415 - torch's import waits for a draw

    run = _Draw(tuple(stimuli), seed, steps)
    ptr, nrn = inputs.draw(n, [run], steps, dt, device="cpu")
    return ptr[0].numpy().astype(np.int64), nrn.numpy(), inputs.stimulated(n, [run])[:, 0]


_routed: dict[int, tuple] = {}  # graph identity -> (the ROUTES it was built under, its weights)


def routed(c: Connectome) -> tuple[np.ndarray, np.ndarray]:
    """Per edge, the graph's weight on the fast route and on the slow one (ROUTES), float32."""
    # Cached per graph and ROUTES: the arrays are the GPU's upload keys, a rewired null gets
    # its own, and a pool worker's Graph carries its parent's.
    if hasattr(c, "w_slow"):
        return c.weight, c.w_slow
    key = (
        tuple(sorted(ROUTES.items(), key=repr)),
        tuple(sorted(CO_TRANSMISSION.items(), key=repr)),
        tuple(sorted(GLIAL_ROUTES.items(), key=repr)),
    )
    if id(c) not in _routed or _routed[id(c)][0] != key:
        fast, slow = np.ones(c.post.size, np.float32), np.zeros(c.post.size, np.float32)
        for (src, dst), (on_fast, on_slow) in ROUTES.items():
            edges = c.out_edges(np.flatnonzero(family(c, src)))
            hit = edges[family(c, dst)[c.post[edges]]]
            fast[hit], slow[hit] = on_fast, on_slow
        slow = c.weight * slow
        if CO_TRANSMISSION:
            for src, spec in sorted(CO_TRANSMISSION.items(), key=lambda kv: _rank(kv[0])):
                if isinstance(spec, (tuple, list)) and len(spec) > 2 and spec[2] != 1.0:
                    edges = c.out_edges(np.flatnonzero(family(c, src)))
                    slow[edges] *= np.float32(spec[2])
        if GLIAL_ROUTES:
            for (src, dst), w_gl in sorted(GLIAL_ROUTES.items(), key=lambda kv: repr(kv[0])):
                edges = c.out_edges(np.flatnonzero(family(c, src)))
                hit = edges[family(c, dst)[c.post[edges]]]
                slow[hit] -= np.float32(abs(w_gl)) * np.abs(c.weight[hit])
        if id(c) not in _routed:
            weakref.finalize(c, _routed.pop, id(c), None)
        signs = bool(slow.size) and bool(slow.min() < 0), bool(slow.size) and bool(slow.max() > 0)
        _routed[id(c)] = key, (c.weight * fast, slow), signs
    return _routed[id(c)][1]


_gaps: dict[int, tuple] = {}
_delays: dict[int, tuple] = {}
LONG_SLOTS = 8  # max multi-block conduction delay is LONG_SLOTS - 1 = 7 blocks (12.6 ms)


def gap(c: Connectome) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """GAP's coupling as a CSR over the cells: ptr, partner, passive nS, spikelet nS (float32).
    Passive coupling is reciprocal (summed contacts x g_passive); spikelets may be rectifying
    `(g_passive, g_sp_fwd)` or bidirectional `(g_passive, g_sp_fwd, g_sp_rev)` (Yaksi 2010, Phelan
    2008). Reads anatomical contact counts from `c.reference` so chemical blockers (`c.blocked`)
    leave electrical synapses intact."""
    key = tuple(sorted(GAP.items(), key=repr))
    if id(c) not in _gaps or _gaps[id(c)][0] != key:
        ref = c.reference if (getattr(c, "reference", None) is not None and c.reference.n == c.n) else c
        # directed edge (src, dst) -> [g_passive, g_spikelet]
        directed: dict[tuple[int, int], list[float]] = {}
        for (a, b), spec in sorted(GAP.items(), key=lambda kv: (_rank(kv[0][0]) + _rank(kv[0][1]), repr(kv[0]))):
            if isinstance(spec, tuple):
                g_pas = float(spec[0])
                g_fwd = float(spec[1])
                g_rev = float(spec[2]) if len(spec) > 2 else 0.0
            else:
                g_pas, g_fwd, g_rev = float(spec), 0.0, 0.0
            fa, fb = family(c, a), family(c, b)
            zero = not g_pas and not g_fwd and not g_rev
            pairs_dir = ((fa, fb, g_fwd),) if a == b else ((fa, fb, g_fwd), (fb, fa, g_rev))
            for src, dst, sp_w in pairs_dir:
                edges = ref.out_edges(np.flatnonzero(src))
                hit = edges[dst[ref.post[edges]]]
                pre = np.repeat(np.arange(ref.n), np.diff(ref.ptr))[hit]
                for i, j, w in zip(pre.tolist(), ref.post[hit].tolist(), np.abs(ref.weight[hit]).tolist(), strict=True):
                    if i == j:
                        continue
                    if zero:
                        directed.pop((i, j), None)
                        directed.pop((j, i), None)
                        continue
                    e1 = directed.setdefault((i, j), [0.0, 0.0])
                    e2 = directed.setdefault((j, i), [0.0, 0.0])
                    e1[0] += g_pas * w
                    e2[0] += g_pas * w
                    if sp_w:
                        e1[1] += sp_w * w
        i = np.array([k[0] for k in directed], np.int64)
        j = np.array([k[1] for k in directed], np.int64)
        g = np.array([v[0] for v in directed.values()], np.float32)
        sp = np.array([v[1] for v in directed.values()], np.float32)
        order = np.lexsort((j, i))
        ptr = np.searchsorted(i[order], np.arange(c.n + 1)).astype(np.int32)
        if id(c) not in _gaps:
            weakref.finalize(c, _gaps.pop, id(c), None)
        _gaps[id(c)] = key, (ptr, j[order].astype(np.int32), g[order], sp[order])
    return _gaps[id(c)][1]


def delay_blocks(c: Connectome) -> np.ndarray:
    """Per-sender axonal conduction delay in delay blocks (1..LONG_SLOTS-1); gap-coupled cells
    stay at 1 (fast electrotonic/giant-axon transmission)."""
    key = (tuple(sorted(CONDUCTION_DELAY.items(), key=repr)), tuple(sorted(GAP.items(), key=repr)))
    if id(c) not in _delays or _delays[id(c)][0] != key:
        d = np.clip(np.rint(by_family(c, CONDUCTION_DELAY, 1.0)), 1, LONG_SLOTS - 1).astype(np.int32)
        if hasattr(c, "neurons") and "delay_blk" in c.neurons:
            own = c.neurons.delay_blk.to_numpy(float)
            d = np.where(np.isnan(own), d, np.clip(np.rint(own), 1, LONG_SLOTS - 1).astype(np.int32))
        gap_ptr = gap(c)[0]
        d[np.diff(gap_ptr) > 0] = 1
        d.setflags(write=False)
        if id(c) not in _delays:
            weakref.finalize(c, _delays.pop, id(c), None)
        _delays[id(c)] = key, d
    return _delays[id(c)][1]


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
    # the coupled cells' voltage at their last delay block's first step, and the block's coupling
    # (sum g, sum g V_partner) every cell holds through it (`gap`)
    vsnap: np.ndarray
    gc: np.ndarray
    gcv: np.ndarray
    ca: np.ndarray   # intracellular [Ca2+] per cell
    atp: np.ndarray  # metabolic energy pool [0, 1] per cell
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
               np.asarray(probe, np.int32), *drive(stimuli, steps, p.dt), seed=seed)  # fmt: skip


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
               np.asarray(probe, np.int32), *drive(stimuli, steps, p.dt), seed=seed)  # fmt: skip
    return launch(c, run_, v_graded=v_graded)[0]


def new_state(c: Connectome, p: Params) -> State:
    """Every cell at its rest with its resources at their steady state, the ring empty."""
    table = rules(c, p)
    max_blk = int(delay_blocks(c).max()) if c.n else 1
    n, ring = c.n, max_blk * p.steps(p.delay) + 1
    zeros = lambda: np.zeros(n)  # noqa: E731 - a local alias
    return State(
        table["v_rest"].copy(), zeros(), zeros(), zeros(), zeros(), zeros(),
        zeros(), zeros(), zeros(),
        table["x0"].copy(), table["x20"].copy(), np.zeros(n, np.int32),
        np.empty((ring, n), np.int32), np.empty((ring, n)), np.empty((ring, n)),
        np.zeros(ring, np.int32), table["v_rest"].copy(), zeros(), zeros(),
        zeros(), np.ones(n), 0,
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
        s.pending, s.pending_b, s.pending_s, s.x, s.x2, s.ca, s.atp,
        s.ref, s.queue, s.queue_x, s.queue_x2, s.qn, s.step, drive_col, drive_g,
        *gap(c), s.vsnap, s.gc, s.gcv, delay_blocks(c), int(run.seed) & 0x7FFFFFFF,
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


@njit(cache=True)
def _noise_u(seed: int, j: int, abs_step: int) -> float:
    """Deterministic uniform sample in [-1, 1): bit-identical to kernel.cu::noise_u."""
    z = (np.uint64(np.uint32(seed)) * np.uint64(0x9E3779B97F4A7C15)
         ^ np.uint64(np.uint32(j)) * np.uint64(0xBF58476D1CE4E5B9)
         ^ np.uint64(np.uint32(abs_step)) * np.uint64(0x94D049BB133111EB))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return np.float64(z >> np.uint64(11)) * (2.0 / 9007199254740992.0) - 1.0


@njit(cache=True)
def _quantal_u(seed: int, j: int, abs_step: int) -> float:
    """Deterministic uniform sample in [0, 1): bit-identical to kernel.cu::quantal_u."""
    z = (np.uint64(np.uint32(seed)) * np.uint64(0x9E3779B97F4A7C15)
         ^ np.uint64(np.uint32(j)) * np.uint64(0xBF58476D1CE4E5B9)
         ^ np.uint64(np.uint32(abs_step)) * np.uint64(0x94D049BB133111EB)
         ^ np.uint64(0xD1B54A32D192ED03))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return np.float64(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(parallel=True, cache=True)
def _integrate(  # noqa: PLR0913 - numba takes flat arrays
    v, ge, gi, gs, gb, m, x, x2, ca, atp, ref, frozen, consts, table, scratch, cnt, spk,
    drive_col, drive_g, t, abs_step, seed, gc, gcv,
):  # fmt: skip
    """One exponential-Euler step, conductances frozen; returns the threshold crossings."""
    # A forced cell (frozen 0) is a terminal whose spikes are the raster's: its inputs move its
    # voltage, and nothing else, so a 49 GOhm ORN terminal cannot fire on a cholinergic LN.
    e_e, amod = consts[0], consts[1]
    n = v.size
    chunk = (n + CHUNKS - 1) // CHUNKS
    for ci in prange(CHUNKS):
        lo = ci * chunk
        k = 0
        for i in range(lo, min(lo + chunk, n)):
            x[i] = 1.0 - (1.0 - x[i]) * table[i, 5]  # the release resources recover every step
            x2[i] = 1.0 - (1.0 - x2[i]) * table[i, 12]
            atp[i] = 1.0 - (1.0 - atp[i]) * table[i, 39]
            m[i] *= amod
            # The slow routes and [Ca2+] enter the step at its start and decay after it, as ge and gi do
            # (Brian2's exponential Euler), frozen or not.
            gb_now, gs_now, ca_now = gb[i], gs[i], ca[i]
            gb[i] *= table[i, 7]
            gs[i] *= table[i, 13]
            ca[i] *= table[i, 32]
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
            desens = table[i, 29]
            ge_d = ge_now / (1.0 + desens * ge_now) if desens > 0.0 else ge_now
            gpcr = table[i, 22]
            if gpcr > 0.0:
                gpcr_k = table[i, 28]
                ge_eff = ge_d * (1.0 + (gpcr * gs_now / (gpcr_k + gs_now) if gpcr_k > 0.0 else gpcr * gs_now))
            else:
                ge_eff = ge_d + gs_now
            gi_eff, gb_eff = gi_now, gb_now
            r_ax = table[i, 21]
            if r_ax > 0.0:
                inv_d = 1.0 / (1.0 + r_ax * (ge_eff + gi_eff + gb_eff))
                ge_eff *= inv_d
                gi_eff *= inv_d
                gb_eff *= inv_d
            g_k_int = table[i, 41]
            bk = table[i, 33]
            if bk > 0.0 and ca_now > 0.0:
                g_k_int += bk * ca_now / (table[i, 34] + ca_now)
            ga = table[i, 35]
            v_rest_i = table[i, 9]
            v_th_i = table[i, 1]
            if ga > 0.0 and v[i] > v_rest_i and v_th_i > v_rest_i:
                u = (v[i] - v_rest_i) / (v_th_i - v_rest_i)
                if u > 1.0:
                    u = 1.0
                g_k_int += ga * u * u
            g_katp = table[i, 40]
            if g_katp > 0.0 and atp[i] < 1.0:
                g_k_int += g_katp * (1.0 - atp[i])
            gb_tot = gb_eff + g_k_int
            e_k = table[i, 30]
            noise = table[i, 26]
            v_noise = noise * _noise_u(seed, i, abs_step) if noise > 0.0 else 0.0
            total = r * (ge_eff + gi_eff + gb_tot + gc[i])
            v_inf = (
                v_rest_i + v_noise + r * (ge_eff * e_e + gi_eff * table[i, 17] + gb_tot * e_k + gcv[i])
            ) / (1.0 + total)
            vi = v_inf + (v[i] - v_inf) * table[i, 2] * np.exp(-table[i, 3] * total)
            ih = table[i, 25]
            if ih > 0.0 and vi < v_rest_i:
                gs[i] += ih * (v_rest_i - vi)
            ge[i] *= ag
            gi[i] *= agi
            v[i] = vi
            if vi > v_th_i and table[i, 6] == 0.0 and frozen[i] > 0:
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
    ptr, post, w, w_slow, modulatory, graded_flag, ge, gi, pending, pending_b, pending_s, ref,
    accumulate, senders, factors, factors2, gap_ptr, gap_idx, gap_sp,
):  # fmt: skip
    """Add each event's conductances to ge, gi, the pending modulatory or slow-route inputs, plus
    any electrical gap-junction spikelets from spiking senders."""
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
        if graded_flag[i] == 0.0:
            for e in range(gap_ptr[i], gap_ptr[i + 1]):
                sp = gap_sp[e]
                if sp > 0.0:
                    j = gap_idx[e]
                    if accumulate or ref[j] == 0:
                        ge[j] += sp


@njit(cache=True)
def _kernel(  # noqa: PLR0912, PLR0913, PLR0915, C901 - numba takes flat arrays; one kernel, one loop
    ptr, post, w, w_slow, modulatory, consts, table, frozen, delay, accumulate, force_ptr,
    force_nrn, steps, out_step, out_nrn, probe, trial0, v_out, g_out, v, ge, gi, gs, gb, m,
    pending, pending_b, pending_s, x, x2, ca, atp, ref,
    queue, queue_x, queue_x2, qn, step0, drive_col, drive_g,
    gap_ptr, gap_idx, gap_g, gap_sp, vsnap, gc, gcv, delay_blk, seed,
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
    coupled = np.flatnonzero(np.diff(gap_ptr))
    ring = queue.shape[0]
    nsp = 0
    for t in range(steps):
        if nsp > out_step.size:  # over SPIKE_CAP: the run is censored here, so stop paying
            return nsp
        now = step0 + t
        if now % delay == 0:  # a block's coupling: its partners' voltages at the block before's start
            for i in coupled:
                a, b = 0.0, 0.0
                for q in range(gap_ptr[i], gap_ptr[i + 1]):
                    gq = np.float64(gap_g[q])
                    a += gq
                    b += gq * vsnap[gap_idx[q]]
                gc[i], gcv[i] = a, b
        ns = _integrate(v, ge, gi, gs, gb, m, x, x2, ca, atp, ref, frozen, consts, table, scratch, cnt, spk,
                        drive_col, drive_g, t, now, seed, gc, gcv)  # fmt: skip
        if now % delay == 0:  # read before the reset, as the graded push reads
            for i in coupled:
                vsnap[i] = v[i]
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
        fut1 = (now + delay) % ring
        if now % delay == 0:
            for q in range(graded.size):
                i = graded[q]
                queue[fut1, qn[fut1]] = i
                queue_x[fut1, qn[fut1]] = max(v[i] - (table[i, 9] + table[i, 27]), 0.0) / v_graded
                queue_x2[fut1, qn[fut1]] = queue_x[fut1, qn[fut1]]
                qn[fut1] += 1
        # The reset precedes this step's delivery: a spiking cell is refractory to the input
        # landing on its spike step, as Brian2's thresholder marks it before the synapses run.
        for q in range(ns):
            i = spk[q]
            v[i] = table[i, 10]  # the reset leaves ge and gi: a spike closes no receptor
            ref[i] = frozen[i]
            fut = (now + delay_blk[i] * delay) % ring
            queue[fut, qn[fut]] = i
            # A terminal's gb, at the field's strength, divides its release probability (PRESYNAPTIC):
            # each component carries less and depletes less, Nagel 2015's division of the rate. Its
            # gs multiplies the event alone, as efficacy does, so the resource stays in [0, 1].
            f, up = 1.0, 1.0
            if table[i, 8] > 0.0:
                f, up = 1.0 / (1.0 + table[i, 8] * gb[i] / pre_half), 1.0 + gs[i] / pre_half
            eff = table[i, 20] * up  # efficacy scales the event, not the depletion
            p_rel, q_sigma = table[i, 36], table[i, 37]
            if p_rel < 1.0 or q_sigma > 0.0:
                u = _quantal_u(seed, i, now)
                if p_rel < 1.0:
                    if u >= p_rel:
                        eff = 0.0
                    elif q_sigma > 0.0:
                        qf = 1.0 + q_sigma * (u / p_rel - 0.5)
                        eff *= qf if qf > 0.0 else 0.0
                else:
                    qf = 1.0 + q_sigma * (u - 0.5)
                    eff *= qf if qf > 0.0 else 0.0
            e_cost = table[i, 38]
            if e_cost > 0.0:
                eff *= atp[i]
            fac = table[i, 23]
            if fac > 0.0:
                fx = x[i] * x2[i] * f * eff
                queue_x[fut, qn[fut]] = fx
                queue_x2[fut, qn[fut]] = fx
                x[i] *= 1.0 - table[i, 4] * f
                x2[i] += fac * (table[i, 24] - x2[i])
            else:
                queue_x[fut, qn[fut]] = x[i] * f * eff
                queue_x2[fut, qn[fut]] = x2[i] * f * eff
                x[i] *= 1.0 - table[i, 4] * f
                x2[i] *= 1.0 - table[i, 11] * f
            gb[i] += table[i, 19] / table[i, 0]  # adapt over r: the spike's own slow K+ conductance
            ca[i] += table[i, 31]
            if e_cost > 0.0:
                atp[i] *= 1.0 - e_cost
            qn[fut] += 1
            if nsp < out_step.size:
                out_step[nsp] = t
                out_nrn[nsp] = i
            nsp += 1
        slot = now % ring
        _deliver(
            ptr, post, w, w_slow, modulatory, table[:, 6], ge, gi, pending, pending_b, pending_s,
            ref, accumulate, queue[slot, : qn[slot]], queue_x[slot, : qn[slot]],
            queue_x2[slot, : qn[slot]], gap_ptr, gap_idx, gap_sp,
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


# ---- Biophysical readouts & homeostatic control -----------------------------------------------


def calcium_trace(
    spikes: Spikes,
    neurons: int | Sequence[int] | np.ndarray | None = None,
    *,
    tau_ca: float = TAU_CA,
    ca_inc: float = 1.0,
    dt_ms: float = 1.0,
    t_ms: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exponential intracellular [Ca2+] readout from `spikes` over `t_ms` at resolution `dt_ms`.

    Returns `(times_ms, ca)`: 1D `(T,)` for a single neuron or population mean (`neurons=None`),
    or 2D `(len(neurons), T)` for an explicit index sequence or boolean mask.
    """
    if t_ms is None:
        t0 = 0.0
        t1 = float(spikes.span[1]) if spikes.span[1] > spikes.span[0] else (
            float(spikes.t_ms.max()) + dt_ms if spikes.t_ms.size else dt_ms
        )
    else:
        t0, t1 = float(t_ms[0]), float(t_ms[1])
    n_bins = max(1, int(np.ceil((t1 - t0) / dt_ms)))
    times = t0 + np.arange(n_bins, dtype=np.float64) * dt_ms
    alpha = float(np.exp(-dt_ms / tau_ca))
    keep = (spikes.t_ms >= t0) & (spikes.t_ms < t1)
    st = spikes.t_ms[keep]
    sn = spikes.neuron[keep]
    bins = np.clip(np.floor((st - t0) / dt_ms).astype(np.int64), 0, n_bins - 1)
    if neurons is None:
        counts = np.bincount(bins, minlength=n_bins).astype(np.float64) / max(spikes.n, 1)
        out = np.empty(n_bins, np.float64)
        cur = 0.0
        for k in range(n_bins):
            cur = cur * alpha + ca_inc * counts[k]
            out[k] = cur
        return times, out
    if isinstance(neurons, (int, np.integer)):
        sel = sn == int(neurons)
        counts = np.bincount(bins[sel], minlength=n_bins).astype(np.float64)
        out = np.empty(n_bins, np.float64)
        cur = 0.0
        for k in range(n_bins):
            cur = cur * alpha + ca_inc * counts[k]
            out[k] = cur
        return times, out
    idx = np.asarray(neurons)
    if idx.dtype == bool:
        idx = np.flatnonzero(idx)
    idx = idx.astype(np.int64)
    out = np.zeros((idx.size, n_bins), np.float64)
    if idx.size == 0:
        return times, out
    pos = np.full(spikes.n, -1, np.int64)
    pos[idx] = np.arange(idx.size, dtype=np.int64)
    rows = pos[sn]
    hit = rows >= 0
    if hit.any():
        np.add.at(out, (rows[hit], bins[hit]), ca_inc)
    for k in range(1, n_bins):
        out[:, k] += out[:, k - 1] * alpha
    return times, out


def _resolve_target_hz(
    c: Connectome, target_hz: float | dict[tuple, float] | np.ndarray | None
) -> np.ndarray:
    if target_hz is None:
        tbl = {k: (float(v[0]) if isinstance(v, (tuple, list)) else float(v)) for k, v in HOMEOSTASIS.items()}
        return by_family(c, tbl, np.nan)
    if isinstance(target_hz, dict):
        tbl = {k: (float(v[0]) if isinstance(v, (tuple, list)) else float(v)) for k, v in target_hz.items()}
        return by_family(c, tbl, np.nan)
    if np.ndim(target_hz) == 0:
        return np.full(c.n, float(target_hz))
    arr = np.asarray(target_hz, np.float64)
    if arr.shape != (c.n,):
        raise ValueError(f"target_hz length {arr.shape} != connectome size {c.n}")
    return arr.copy()


class HomeostaticController:
    """Slow block-level threshold setpoint drift controller (Apostolopoulou & Lin 2020; Schlegel 2024)."""

    def __init__(
        self,
        c: Connectome,
        target_hz: float | dict[tuple, float] | np.ndarray | None = None,
        *,
        tau_ms: float = 1000.0,
        gain_mv: float = 2.0,
        bounds: tuple[float, float] = (-15.0, 20.0),
    ) -> None:
        self.target_hz = _resolve_target_hz(c, target_hz)
        self.active = np.isfinite(self.target_hz) & ~terminals(c)
        self.tau_ms = float(tau_ms)
        self.gain_mv = float(gain_mv)
        self.bounds = (float(bounds[0]), float(bounds[1]))
        self.offsets = np.zeros(c.n, np.float64)
        self.rate_ema = np.where(self.active, self.target_hz, 0.0)

    def update_from_rates(self, observed_hz: np.ndarray, block_ms: float) -> np.ndarray:
        """Advance the slow firing-rate EMA and threshold offsets from one block's per-cell Hz."""
        alpha = 1.0 - float(np.exp(-block_ms / max(self.tau_ms, 1e-6)))
        self.rate_ema = np.where(self.active, self.rate_ema + alpha * (observed_hz - self.rate_ema), 0.0)
        step = self.gain_mv * np.log((np.maximum(self.rate_ema, 0.0) + 0.5) / (np.maximum(self.target_hz, 0.0) + 0.5))
        self.offsets = np.where(
            self.active,
            np.clip(self.offsets + alpha * step, self.bounds[0], self.bounds[1]),
            0.0,
        )
        return self.offsets

    def step(self, spikes: Spikes, block_ms: float, t0_ms: float = 0.0) -> np.ndarray:
        """Count spikes in `[t0_ms, t0_ms + block_ms)` and drift threshold offsets one block."""
        if spikes.recorded is None:
            win = (spikes.t_ms >= t0_ms) & (spikes.t_ms < t0_ms + block_ms)
            counts = np.bincount(spikes.neuron[win], minlength=spikes.n).astype(np.float64)
        else:
            counts = spikes.counts.astype(np.float64)
        return self.update_from_rates(counts / max(block_ms / 1000.0, 1e-9), block_ms)

    def apply(self, c: Connectome) -> Connectome:
        """Return a connectome view carrying the controller's current `v_th_offset` column."""
        return replace(c, neurons=c.neurons.assign(v_th_offset=self.offsets))


def homeostatic_offsets(
    c: Connectome,
    p: Params,
    target_hz: float | dict[tuple, float] | np.ndarray | None = None,
    *,
    observed_hz: np.ndarray | None = None,
    blocks: int = 3,
    block_ms: float = 200.0,
    gain_mv: float = 2.0,
    tau_ms: float = 1000.0,
    bounds: tuple[float, float] = (-15.0, 20.0),
    stimuli: Sequence[Stimulus] = (),
    seed: int = 0,
) -> np.ndarray:
    """Per-neuron threshold offsets (mV) steering unforced cells toward `target_hz`.

    When `observed_hz` is given, computes the setpoint shift directly in O(n). Otherwise runs a
    slow block-level drift controller (`HomeostaticController`) over `blocks` consecutive blocks
    continuing one kernel state.
    """
    ctrl = HomeostaticController(c, target_hz, tau_ms=tau_ms, gain_mv=gain_mv, bounds=bounds)
    if not ctrl.active.any():
        return ctrl.offsets
    if observed_hz is not None:
        obs = np.asarray(observed_hz, np.float64)
        step = gain_mv * np.log((np.maximum(obs, 0.0) + 0.5) / (np.maximum(ctrl.target_hz, 0.0) + 0.5))
        return np.where(ctrl.active, np.clip(step, bounds[0], bounds[1]), 0.0)
    state: State | None = None
    cur_c = c
    for blk in range(max(int(blocks), 1)):
        if blk == 0:
            run_ = prepare(cur_c, p, stimuli, block_ms, seed + blk)
            spikes, state = launch(cur_c, run_)
            ctrl.step(spikes, block_ms, t0_ms=0.0)
        else:
            stims_blk, total = forced(cur_c, stimuli, block_ms, 0.0)
            steps = p.steps(total)
            fptr, fnrn, stim_mask = _raster(cur_c.n, stims_blk, steps, p.dt, seed + blk)
            run_ = Run(p, steps, 0, fptr, fnrn, stim_mask, np.empty(0, np.int32),
                       *drive(stims_blk, steps, p.dt), seed=seed + blk)  # fmt: skip
            spikes, state = launch(cur_c, run_, state=state)
            ctrl.step(spikes, block_ms, t0_ms=0.0)
        cur_c = ctrl.apply(c)
        if state is not None and state.step < 0:
            break
    return ctrl.offsets


def lfp(
    spikes: Spikes | np.ndarray,
    t_ms: tuple[float, float] | float | np.ndarray | None = None,
    bin_ms: float = 2.0,
    band: tuple[float, float] = (20.0, 30.0),
    *,
    sel: np.ndarray | None = None,
) -> dict[str, object]:
    """Population LFP readout and 20-30 Hz oscillatory band power (van Swinderen & Greenspan 2003)."""
    if isinstance(spikes, Spikes):
        st = spikes.t_ms
        n_cells = spikes.n
        if sel is not None:
            sel_arr = np.asarray(sel)
            if sel_arr.dtype == bool:
                keep_n = sel_arr[spikes.neuron]
                n_cells = int(sel_arr.sum())
            else:
                member = np.zeros(spikes.n, bool)
                member[sel_arr] = True
                keep_n = member[spikes.neuron]
                n_cells = int(sel_arr.size)
            st = st[keep_n]
    else:
        st = np.asarray(spikes, np.float64)
        n_cells = 1
    if t_ms is None:
        t0 = 0.0
        t1 = float(st.max()) + bin_ms if st.size else bin_ms
    elif isinstance(t_ms, (int, float, np.number)):
        t0, t1 = 0.0, float(t_ms)
    else:
        arr = np.asarray(t_ms, np.float64)
        t0, t1 = float(arr[0]), float(arr[-1])
    n_bins = max(2, int(np.ceil((t1 - t0) / bin_ms)))
    edges = t0 + np.arange(n_bins + 1, dtype=np.float64) * bin_ms
    counts, _ = np.histogram(st[(st >= t0) & (st < t1)], bins=edges)
    raw = counts.astype(np.float64) / (max(n_cells, 1) * (bin_ms / 1000.0))
    centered = raw - raw.mean()
    freqs = np.fft.rfftfreq(n_bins, d=bin_ms / 1000.0)
    spec = np.fft.rfft(centered)
    psd = (np.abs(spec) ** 2) / n_bins
    f_lo, f_hi = float(band[0]), float(band[1])
    in_band = (freqs >= f_lo) & (freqs <= f_hi)
    band_lfp = np.fft.irfft(spec * in_band, n=n_bins)
    band_power = float(psd[in_band].sum())
    total_power = float(psd[freqs > 0].sum())
    band_fraction = float(band_power / total_power) if total_power > 0.0 else 0.0
    peak_hz = float(freqs[in_band][int(np.argmax(psd[in_band]))]) if in_band.any() and psd[in_band].any() else 0.0
    return {
        "t_ms": edges[:-1],
        "raw": raw,
        "band_lfp": band_lfp,
        "freqs_hz": freqs,
        "psd": psd,
        "band_power": band_power,
        "total_power": total_power,
        "band_fraction": band_fraction,
        "peak_hz": peak_hz,
    }
