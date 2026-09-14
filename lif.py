"""Conductance LIF on a Connectome: numba kernel with Brian2's step order and refractory rules."""

# file-length-ok: the per-family tables with their sources and the kernel they feed share one home

from __future__ import annotations

import weakref
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numba import config, njit, prange, set_num_threads

if TYPE_CHECKING:
    from collections.abc import Sequence

    from connectome import Connectome

SPIKE_CAP = 20_000_000
# parallel integration writes spikers into disjoint per-chunk scratch ranges
CHUNKS = 256
# The integration pass barriers every 0.1 ms step, so a thread sharing a core with anything
# else stalls all of them. Two cores free: 0.38 s per simulated s against 0.59 with all 16.
set_num_threads(max(1, config.NUMBA_NUM_THREADS - 2))

# Synapses are conductances with reversal potentials; each constant's recording and the
# reasons for it are in research/physiology-by-family.md "Conductances".
E_E, E_I = 0.0, -60.0  # mV: nicotinic and GABA-A reversal
G_SYN = 0.1  # nS per synaptic contact (Tobin 2017); `gain` scales it
# Input resistance is R_X_N / in_synapses for every family R_IN does not record: R x N is the
# near-invariant over the recorded families (research/gain-wall.md), and R_X_N its geometric
# mean, in GOhm x synapses, pinned from the full graph by `r_x_n` (tests/test_lif.py).
R_X_N = 4294.63
TAU_MOD = 1000.0  # ms, the modulatory state m's decay; nothing reads m until step 10
# mV of a graded cell's rectified drive per block event, a declared unit
V_GRADED = 10.0
# Every run starts this long under SPONTANEOUS before its stimuli, so a trial begins at the
# network's operating point, not at silent rest; `Spikes.t_ms` is negative during it.
BASELINE_MS = 1000.0
# Spontaneous rate in Hz per sensory family, (neurons column, value) -> Hz, each from a
# recording (research/physiology-by-family.md "Baseline"); central neurons get no forced rate.
SPONTANEOUS = {
    ("class", "olfactory"): 10.7,  # Dweck and Carlson 2023 Fig 2D, 32 ORN classes
    ("class", "gustatory"): 1.5,  # Dweck and Carlson 2023 Fig 2B, 2E, labellar GRNs
    ("type", "TRN_VP2"): 37.0,  # Budelli 2019, arista hot cells at 25 C
}
# Presynaptic depression per family, (column, value) -> (release, tau_rec ms); every other
# family takes `Params.release` and `tau_rec` (research/physiology-by-family.md "Baseline").
DEPRESSION = {
    ("class", "olfactory"): (
        0.22,
        893.0,
    ),  # Nagel, Hong and Wilson 2015 Fig 1c, ORN to PN
}
# Spike threshold in mV per family, read, never fit; every other family takes `Params.v_th`
# (research/physiology-by-family.md "Excitability").
V_TH = {
    ("type", "KCab-c"): -39.0, ("type", "KCab-m"): -39.0, ("type", "KCab-p"): -39.0,
    ("type", "KCab-s"): -39.0,
    ("type", "KCa'b'-ap1"): -44.0, ("type", "KCa'b'-ap2"): -44.0, ("type", "KCa'b'-m"): -44.0,
    ("type", "KCg-d"): -36.0, ("type", "KCg-m"): -36.0, ("type", "KCg-s1"): -36.0,
    ("type", "KCg-s2"): -36.0, ("type", "KCg-s3"): -36.0, ("type", "KCg-s4"): -36.0,
    ("class", "ALLN"): -39.0,
}  # fmt: skip
# Membrane time constant in ms per family, the four families with a direct measurement and
# the GF's passive fit; every other family takes `Params.tau_m`.
TAU_M = {
    ("type", "DNp01"): 1.6,  # Moreno-Sanchez 2024: R_m 2,299 Ohm cm2 x C_m 0.7 uF/cm2, passive fit
    ("type", "KCab-c"): 190.0, ("type", "KCab-m"): 190.0, ("type", "KCab-p"): 190.0,
    ("type", "KCab-s"): 190.0,  # Groschner 2018 Fig 2H, in vivo, n 108
    ("type", "KCa'b'-ap1"): 118.0, ("type", "KCa'b'-ap2"): 118.0,
    ("type", "KCa'b'-m"): 118.0,  # Groschner 2018 Fig 2Q, n 18
    ("type", "KCg-d"): 200.0, ("type", "KCg-m"): 200.0, ("type", "KCg-s1"): 200.0,
    ("type", "KCg-s2"): 200.0, ("type", "KCg-s3"): 200.0,
    ("type", "KCg-s4"): 200.0,  # Turner 2008: KCs unspecified by class, over 200 ms
    ("type", "HSE"): 4.9, ("type", "HSN"): 4.9, ("type", "HSS"): 4.9,  # Cuntz 2013 Table 3, n 14
    ("type", "MBON14"): 16.06,  # Hafez 2023 Table 1, MBON-a3, n 5
}  # fmt: skip
# Graded cells: no threshold, one factor event per delay block.
GRADED = {("type", "APL"): 1.0}
# Recorded somatic input resistance in MOhm per family and the family's MaleCNS selector: a
# recorded family reads its recording, and R_X_N is the geometric mean of R x N over these
# rows, all calibration (research/gain-wall.md "The resistance rule's anchor").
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
# Effective transmission per (pre family, post family): the fraction of an edge's conductance
# on the fast route, its transmitter's reversal, and on the slow GABA-B route; every other
# edge is (1, 0), and a null reads the table on its own edges. KC-to-KC synapses are 63% of
# a KC's excitatory input here and muscarinic in the fly, KC axons carrying no nicotinic
# receptor (Manoim 2022), so their fast excitation is zero; the graph and `in_synapses` stay.
ROUTES = {(("class", "Kenyon_Cell"), ("class", "Kenyon_Cell")): (0.0, 0.0)}


@dataclass(frozen=True)
class Params:
    gain: float
    inh_ratio: float = 1.0  # inhibitory conductances scale by gain * inh_ratio
    dt: float = 0.1  # ms
    v_rest: float = -52.0  # mV
    v_th: float = -45.0  # for the families V_TH does not name
    v_reset: float = -52.0
    tau_m: float = 20.0  # ms, for the families TAU_M does not name
    tau_s: float = 5.0
    refractory: float = 2.2
    delay: float = 1.8
    # Refractory neurons: "drop" input with g frozen (Brian2, so Shiu), or "accumulate" it with
    # g decaying and only v held. Step-8 search dimension; windows in research/shiu-on-malecns.md.
    refractory_input: str = "drop"
    # The release resource a spike carries, x_i, for the families DEPRESSION does not name.
    release: float = 0.0
    tau_rec: float = 1000.0  # ms

    def steps(self, ms: float) -> int:
        return round(ms / self.dt)


@dataclass(frozen=True)
class Stimulus:
    """Forced Poisson spiking of `neurons` at `rate_hz` during [t0_ms, t1_ms)."""

    neurons: np.ndarray
    rate_hz: float | np.ndarray  # one rate, or one per ms from t0_ms
    t0_ms: float
    t1_ms: float
    scale: np.ndarray | None = None  # factor on the rate per neuron of `neurons`; 1 when None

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
    t_ms: np.ndarray  # from -BASELINE_MS; the trial's stimuli start at 0
    neuron: np.ndarray
    n: int
    # A run past a cap keeps the records to that time and is censored: its counts are lower
    # bounds, never infinite. Callers read the flag; a censored gate trial fails the candidate.
    censored: bool = False
    v: np.ndarray | None = None  # (probes, trial steps) mV, the probed neurons from 0 ms

    def _window(self, t0: float, t1: float) -> np.ndarray:
        return (self.t_ms >= t0) & (self.t_ms < t1)

    def count(self, sel: np.ndarray, t0: float, t1: float) -> int:
        member = np.zeros(self.n, bool)
        member[sel] = True
        return int((self._window(t0, t1) & member[self.neuron]).sum())

    def rate(self, sel: np.ndarray, t0: float, t1: float) -> float:
        """Mean firing rate in Hz per neuron of `sel` over [t0, t1) ms."""
        return self.count(sel, t0, t1) / max(len(sel), 1) / ((t1 - t0) / 1000)

    def active_fraction(self, t0: float, t1: float, sel: np.ndarray | None = None) -> float:
        """Fraction of `sel` (everyone when None) with a spike in [t0, t1)."""
        nrn = self.neuron[self._window(t0, t1)]
        if sel is None:
            return np.unique(nrn).size / self.n
        member = np.zeros(self.n, bool)
        member[sel] = True
        return np.unique(nrn[member[nrn]]).size / max(len(sel), 1)

    def first(self, i: int) -> float:
        """Time in ms of neuron i's first spike, inf if it never fires."""
        t = self.t_ms[self.neuron == i]
        return float(t.min()) if t.size else np.inf


def by_family(c: Connectome, table: dict[tuple[str, str], float], default: float) -> np.ndarray:
    """Per neuron, the table's value for its (column, value) family, `default` elsewhere."""
    out = np.full(c.n, float(default))
    for (column, value), number in table.items():
        if column in c.neurons:
            out[(c.neurons[column] == value).to_numpy()] = number
    return out


def spontaneous(c: Connectome) -> np.ndarray:
    """Spontaneous rate in Hz per neuron from SPONTANEOUS, 0 for every central neuron."""
    return by_family(c, SPONTANEOUS, 0.0)


def depression(c: Connectome, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """Per neuron, the release fraction and tau_rec in ms: DEPRESSION's family or `p`'s."""
    release = by_family(c, {k: v[0] for k, v in DEPRESSION.items()}, p.release)
    tau_rec = by_family(c, {k: v[1] for k, v in DEPRESSION.items()}, p.tau_rec)
    return release, tau_rec


def resistance(c: Connectome) -> np.ndarray:
    """Input resistance in GOhm per neuron: R_IN's recording for its families, else R_X_N / N."""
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


def rules(c: Connectome, p: Params) -> dict[str, np.ndarray]:
    """Every per-neuron array the kernels read, in the GPU table's field order."""
    release, tau_rec = depression(c, p)
    tau_m = by_family(c, TAU_M, p.tau_m)
    return {
        "r": resistance(c),
        "v_th": by_family(c, V_TH, p.v_th),
        "am": np.exp(-p.dt / tau_m),
        "dt_tau": p.dt / tau_m,
        "release": release,
        "ad": np.exp(-p.dt / tau_rec),
        "graded": by_family(c, GRADED, 0.0),
    }


def forced(
    c: Connectome, stimuli: Sequence[Stimulus], duration_ms: float
) -> tuple[list[Stimulus], float]:
    """The run's stimulus list on kernel time and its length: the baseline, then `stimuli`."""
    total = BASELINE_MS + duration_ms
    hz = spontaneous(c)
    idx = np.flatnonzero(hz).astype(np.int32)
    background = [Stimulus(idx, 1.0, 0.0, total, hz[idx])] if idx.size else []
    shifted = [
        replace(s, t0_ms=s.t0_ms + BASELINE_MS, t1_ms=s.t1_ms + BASELINE_MS) for s in stimuli
    ]
    return background + shifted, total


SPARSE = 0.05  # a per-step probability under this draws counts then positions, else every step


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
        neurons = np.asarray(s.neurons, np.int32)
        stimulated[neurons] = True
        a, b = round(s.t0_ms / dt), min(round(s.t1_ms / dt), steps)
        rate = s.rate_per_step(dt)[: b - a]
        scale = np.ones(neurons.size) if s.scale is None else np.asarray(s.scale, float)
        prob = rate[:, None] * (dt / 1000) * scale[None, :]
        if np.ptp(rate) == 0 and prob.max() < SPARSE:
            hit_t, hit_k = _sparse(rng, prob[0], b - a)
        else:
            hit_t, hit_k = np.nonzero(rng.random((b - a, neurons.size)) < prob)
        step.append(hit_t + a)
        nrn.append(neurons[hit_k])
    key = np.unique(np.concatenate(step) * n + np.concatenate(nrn))
    step, nrn = key // n, (key % n).astype(np.int32)
    ptr = np.concatenate(([0], np.cumsum(np.bincount(step, minlength=steps))))
    return ptr.astype(np.int64), nrn, stimulated


_routed: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # graph identity -> its routed weights


def routed(c: Connectome) -> tuple[np.ndarray, np.ndarray]:
    """Per edge, the graph's weight on the fast route and on the slow one (ROUTES), float32."""
    # Cached per graph: the arrays are the GPU's upload keys, and a rewired null gets its own.
    if id(c) not in _routed:
        fast, slow = np.ones(c.post.size, np.float32), np.zeros(c.post.size, np.float32)
        pre = c.pre
        for (src, dst), (on_fast, on_slow) in ROUTES.items():
            hit = (by_family(c, {src: 1.0}, 0.0)[pre] * by_family(c, {dst: 1.0}, 0.0)[c.post]) > 0
            fast[hit], slow[hit] = on_fast, on_slow
        _routed[id(c)] = c.weight * fast, c.weight * slow
        weakref.finalize(c, _routed.pop, id(c), None)
    return _routed[id(c)]


def conductances(c: Connectome, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """Per edge and route, the signed nS a spike adds: weight x gain x G_SYN, x inh_ratio if inh."""
    fast, slow = routed(c)
    inh = np.where(c.weight < 0, p.inh_ratio, 1.0)
    return fast * (p.gain * G_SYN) * inh, slow * (p.gain * G_SYN) * inh


def run(  # noqa: PLR0913 - the graph, its params, the trial and what to record
    c: Connectome, p: Params, duration_ms: float, *, stimuli: Sequence[Stimulus] = (),
    seed: int = 0, probe: Sequence[int] = (),
) -> Spikes:  # fmt: skip
    """`duration_ms` of `stimuli` after the baseline, on this process's kernel."""
    stimuli, total = forced(c, stimuli, duration_ms)
    return simulate(c, p, stimuli, total, seed, probe)


def simulate(  # noqa: PLR0913 - the graph, its params, the forced list and what to record
    c: Connectome, p: Params, stimuli: Sequence[Stimulus], total_ms: float, seed: int,
    probe: Sequence[int] = (),
) -> Spikes:  # fmt: skip
    """The kernel over `total_ms` of kernel time under `stimuli` as `forced` lists them."""
    if p.refractory_input not in ("drop", "accumulate"):
        msg = f"refractory_input must be 'drop' or 'accumulate', got {p.refractory_input!r}"
        raise ValueError(msg)
    steps = p.steps(total_ms)
    force_ptr, force_nrn, stimulated = _raster(c.n, stimuli, steps, p.dt, seed)
    frozen = np.full(c.n, p.steps(p.refractory), np.int32)
    frozen[stimulated] = 0
    consts = (
        p.v_rest,
        p.v_reset,
        np.exp(-p.dt / p.tau_s),
        E_E,
        E_I,
        np.exp(-p.dt / TAU_MOD),
    )
    table = np.stack(list(rules(c, p).values()), 1)
    out_step, out_nrn = np.empty(SPIKE_CAP, np.int32), np.empty(SPIKE_CAP, np.int32)
    probe = np.asarray(probe, np.int32)
    trial0 = p.steps(BASELINE_MS)
    v_out = np.empty((probe.size, steps - trial0))
    fast, _ = conductances(c, p)  # the slow route lands in 9b
    nsp = _kernel(
        c.ptr, c.post, fast, c.modulatory, consts, table, frozen, p.steps(p.delay),
        p.refractory_input == "accumulate", force_ptr, force_nrn, steps, out_step, out_nrn,
        probe, trial0, v_out,
    )  # fmt: skip
    kept = min(nsp, SPIKE_CAP)
    return Spikes(
        out_step[:kept] * p.dt - BASELINE_MS,
        out_nrn[:kept].copy(),
        c.n,
        nsp > SPIKE_CAP,
        v_out if probe.size else None,
    )


# The kernels take flat arrays and a constants tuple, which is what numba compiles well.
# table columns: r, v_th, am, dt_tau, release, ad, graded (lif.rules).


@njit(parallel=True, cache=True)
def _integrate(  # noqa: PLR0913 - numba takes flat arrays
    v, ge, gi, m, x, ref, frozen, consts, table, accumulate, scratch, cnt, spk
):  # fmt: skip
    """One exponential-Euler step, conductances frozen; returns the threshold crossings."""
    # A forced cell (frozen 0) is a terminal whose spikes are the raster's: its inputs move its
    # voltage, and nothing else, so a 49 GOhm ORN terminal cannot fire on a cholinergic LN.
    v_rest, _, ag, e_e, e_i, amod = consts
    n = v.size
    chunk = (n + CHUNKS - 1) // CHUNKS
    for ci in prange(CHUNKS):
        lo = ci * chunk
        k = 0
        for i in range(lo, min(lo + chunk, n)):
            x[i] = 1.0 - (1.0 - x[i]) * table[i, 5]  # the release resource recovers every step
            m[i] *= amod
            if ref[i] > 0:  # ref counts steps until integration resumes; frozen while > 0 after
                ref[i] -= 1
                if ref[i] > 0:
                    if accumulate:
                        ge[i] *= ag
                        gi[i] *= ag
                    continue
            r = table[i, 0]
            total = r * (ge[i] + gi[i])
            v_inf = (v_rest + r * (ge[i] * e_e + gi[i] * e_i)) / (1.0 + total)
            vi = v_inf + (v[i] - v_inf) * table[i, 2] * np.exp(-table[i, 3] * total)
            ge[i] *= ag
            gi[i] *= ag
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
    ptr, post, w, modulatory, ge, gi, pending, ref, accumulate, senders, factors
):  # fmt: skip
    """Add each event's conductances to ge, gi or the pending modulatory input."""
    for q in range(senders.size):
        i, f = senders[q], factors[q]
        if modulatory[i]:
            for e in range(ptr[i], ptr[i + 1]):
                pending[post[e]] += w[e] * f
            continue
        for e in range(ptr[i], ptr[i + 1]):
            j = post[e]
            if accumulate or ref[j] == 0:
                if w[e] < 0:
                    gi[j] -= w[e] * f
                else:
                    ge[j] += w[e] * f


@njit(cache=True)
def _kernel(  # noqa: PLR0913 - numba takes flat arrays
    ptr, post, w, modulatory, consts, table, frozen, delay, accumulate, force_ptr, force_nrn,
    steps, out_step, out_nrn, probe, trial0, v_out,
):  # fmt: skip
    """Brian2's step order: integrate, threshold, deliver delayed events, reset."""
    # A spike at step k holds v for steps k+1 .. k+R-1 (R = refractory/dt). Without accumulate g
    # is held too and input is dropped, as Brian2's `unless refractory` gates the synaptic write.
    v_rest, v_reset = consts[0], consts[1]
    n = frozen.size
    v = np.full(n, v_rest)
    ge, gi, m, pending = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    x = np.ones(n)
    ref = np.zeros(n, np.int32)
    scratch, spk = np.empty(n, np.int32), np.empty(n, np.int32)
    cnt = np.zeros(CHUNKS, np.int32)
    graded = np.flatnonzero(table[:, 6])
    ring = delay + 1
    queue = np.empty((ring, n), np.int32)  # senders per slot, with the factor each event carries
    queue_x = np.empty((ring, n))
    qn = np.zeros(ring, np.int32)
    nsp = 0
    for t in range(steps):
        if nsp > out_step.size:  # over SPIKE_CAP: the run is censored here, so stop paying
            return nsp
        ns = _integrate(v, ge, gi, m, x, ref, frozen, consts, table, accumulate, scratch, cnt, spk)
        for q in range(force_ptr[t], force_ptr[t + 1]):
            spk[ns] = force_nrn[q]
            ns += 1
        if t >= trial0:
            for q in range(probe.size):
                v_out[q, t - trial0] = v[probe[q]]
        slot = t % ring
        _deliver(
            ptr,
            post,
            w,
            modulatory,
            ge,
            gi,
            pending,
            ref,
            accumulate,
            queue[slot, : qn[slot]],
            queue_x[slot, : qn[slot]],
        )
        qn[slot] = 0
        fut = (t + delay) % ring
        if t % delay == 0:
            for q in range(graded.size):
                i = graded[q]
                queue[fut, qn[fut]] = i
                queue_x[fut, qn[fut]] = max(v[i] - v_rest, 0.0) / V_GRADED
                qn[fut] += 1
        for q in range(ns):
            i = spk[q]
            v[i] = v_reset
            ge[i] = 0.0
            gi[i] = 0.0
            ref[i] = frozen[i]
            queue[fut, qn[fut]] = i
            queue_x[fut, qn[fut]] = x[i]
            x[i] *= 1.0 - table[i, 4]
            qn[fut] += 1
            if nsp < out_step.size:
                out_step[nsp] = t
                out_nrn[nsp] = i
            nsp += 1
        if (t + 1) % delay == 0:
            for i in range(n):
                m[i] += pending[i]
                pending[i] = 0.0
    return nsp
