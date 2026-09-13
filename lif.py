"""Shiu 2024 LIF on a Connectome: numba kernel with Brian2's step order and refractory rules."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numba import config, njit, prange, set_num_threads

if TYPE_CHECKING:
    from collections.abc import Sequence

    from connectome import Connectome

SPIKE_CAP = 20_000_000
# Input synapses of the ipsilateral GF (16,051), the one cell with a modelled unitary EPSP that
# Shiu's `w_syn` matches at gain 1, so the size rule scales small cells up and leaves GF alone.
SIZE_REF = 16_000.0
CHUNKS = 256  # parallel integration writes spikers into disjoint per-chunk scratch ranges
# The integration pass barriers every 0.1 ms step, so a thread sharing a core with anything
# else stalls all of them. Two cores free: 0.38 s per simulated s against 0.59 with all 16.
set_num_threads(max(1, config.NUMBA_NUM_THREADS - 2))

# Every run starts this long under SPONTANEOUS before its stimuli, so a trial begins at the
# network's operating point, not at silent rest; `Spikes.t_ms` is negative during it.
BASELINE_MS = 1000.0
# Spontaneous rate in Hz per sensory family, (neurons column, value) -> Hz, each from a
# recording (research/physiology-by-family.md "Baseline"). Central neurons get no forced
# rate, and a family with no spike recording (JO, hygrosensory, cold cells) is absent.
SPONTANEOUS = {
    ("class", "olfactory"): 10.7,  # Dweck and Carlson 2023 Fig 2D, the mean over 32 ORN classes
    ("class", "gustatory"): 1.5,  # Dweck and Carlson 2023 Fig 2B, 2E: labellar bitter, sugar, water
    ("type", "TRN_VP2"): 37.0,  # Budelli 2019, arista hot cells at 25 C
}
# Presynaptic depression per family, (column, value) -> (release, tau_rec ms), each from a
# recording; every other family takes `Params.release` and `tau_rec`. The resource is the
# presynaptic cell's, so the ORN to LN fit (0.25, 1566 ms, Nagel and Wilson 2016 Fig 6) cannot
# sit beside the ORN to PN one; the PN row carries the ORN.
DEPRESSION = {
    ("class", "olfactory"): (0.22, 893.0),  # Nagel, Hong and Wilson 2015 Fig 1c, ORN to PN
}


@dataclass(frozen=True)
class Params:
    gain: float
    inh_ratio: float = 1.0  # inhibitory weights scale by gain * inh_ratio
    dt: float = 0.1  # ms
    v_rest: float = -52.0  # mV
    v_th: float = -45.0
    v_reset: float = -52.0
    tau_m: float = 20.0  # ms
    tau_s: float = 5.0
    refractory: float = 2.2
    delay: float = 1.8
    w_syn: float = 0.275  # mV per synapse, scaled by gain
    # Refractory neurons: "drop" input with g frozen (Brian2, so Shiu), or "accumulate" it with
    # g decaying and only v held. Step-8 search dimension; windows in research/shiu-on-malecns.md.
    refractory_input: str = "drop"
    # Step-5 per-neuron rules, each off at its default: the size rule (`scale`) and the release
    # resource a spike carries, x_i * mod_i, for the families DEPRESSION does not name.
    size_power: float = 0.0
    release: float = 0.0
    tau_rec: float = 1000.0  # ms
    modulatory: float = 1.0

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
    """One `run` call as data: the graph, its Params, duration, stimuli and seed."""

    c: Connectome
    p: Params
    duration_ms: float
    stimuli: Sequence[Stimulus]
    seed: int


@dataclass(frozen=True)
class Spikes:
    t_ms: np.ndarray  # from -BASELINE_MS; the trial's stimuli start at 0
    neuron: np.ndarray
    n: int
    # A run past a cap keeps the records to that time and is censored: its counts are lower
    # bounds, never infinite. Callers read the flag; a censored gate trial fails the candidate.
    censored: bool = False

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


def forced(
    c: Connectome, stimuli: Sequence[Stimulus], duration_ms: float
) -> tuple[list[Stimulus], float]:
    """The run's whole stimulus list on kernel time, from the baseline's start, and its length:
    SPONTANEOUS throughout, then `stimuli` shifted by BASELINE_MS."""
    total = BASELINE_MS + duration_ms
    hz = spontaneous(c)
    idx = np.flatnonzero(hz).astype(np.int32)
    background = [Stimulus(idx, 1.0, 0.0, total, hz[idx])] if idx.size else []
    shifted = [
        replace(s, t0_ms=s.t0_ms + BASELINE_MS, t1_ms=s.t1_ms + BASELINE_MS) for s in stimuli
    ]
    return background + shifted, total


def _raster(
    n: int, stimuli: Sequence[Stimulus], steps: int, dt: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forced spikes as a CSR over steps, plus the mask of stimulated neurons."""
    # Two stimuli on one neuron (its spontaneous rate under a forced train) may draw the same
    # step; a neuron spikes once per step, so the duplicates go.
    rng = np.random.default_rng(seed)
    stimulated = np.zeros(n, bool)
    step, nrn = [np.empty(0, np.int64)], [np.empty(0, np.int32)]
    for s in stimuli:
        neurons = np.asarray(s.neurons, np.int32)
        stimulated[neurons] = True
        a, b = round(s.t0_ms / dt), min(round(s.t1_ms / dt), steps)
        prob = s.rate_per_step(dt)[: b - a, None] * (dt / 1000)
        if s.scale is not None:
            prob = prob * np.asarray(s.scale, float)[None, :]
        hit_t, hit_k = np.nonzero(rng.random((b - a, neurons.size)) < prob)
        step.append(hit_t + a)
        nrn.append(neurons[hit_k])
    key = np.unique(np.concatenate(step) * n + np.concatenate(nrn))
    step, nrn = key // n, (key % n).astype(np.int32)
    ptr = np.concatenate(([0], np.cumsum(np.bincount(step, minlength=steps))))
    return ptr.astype(np.int64), nrn, stimulated


def scale(c: Connectome, p: Params) -> np.ndarray:
    """Postsynaptic factor per neuron, (SIZE_REF / in_synapses) ** size_power; 1 without input."""
    out = np.ones(c.n)
    has = c.in_synapses > 0
    out[has] = (SIZE_REF / c.in_synapses[has]) ** p.size_power
    return out


def run(
    c: Connectome, p: Params, duration_ms: float, *, stimuli: Sequence[Stimulus] = (), seed: int = 0
) -> Spikes:
    """`duration_ms` of `stimuli` after the baseline, on this process's kernel."""
    return simulate(c, p, *forced(c, stimuli, duration_ms), seed)


def simulate(
    c: Connectome, p: Params, stimuli: Sequence[Stimulus], total_ms: float, seed: int
) -> Spikes:
    """The kernel over `total_ms` of kernel time under `stimuli` as `forced` lists them."""
    if p.refractory_input not in ("drop", "accumulate"):
        msg = f"refractory_input must be 'drop' or 'accumulate', got {p.refractory_input!r}"
        raise ValueError(msg)
    steps = p.steps(total_ms)
    force_ptr, force_nrn, stimulated = _raster(c.n, stimuli, steps, p.dt, seed)
    frozen = np.full(c.n, p.steps(p.refractory), np.int32)
    frozen[stimulated] = 0
    am, ag = np.exp(-p.dt / p.tau_m), np.exp(-p.dt / p.tau_s)
    consts = (p.v_rest, p.v_th, p.v_reset, am, ag, p.tau_s / (p.tau_m - p.tau_s) * (am - ag))
    release, tau_rec = depression(c, p)
    out_step, out_nrn = np.empty(SPIKE_CAP, np.int32), np.empty(SPIKE_CAP, np.int32)
    # Per delivered synapse, on both kernels in this float order: float32(weight * gain * w_syn)
    # times inh_ratio if inhibitory, times scale[post], times the spike's x_i * mod_i.
    w = c.weight * (p.gain * p.w_syn) * np.where(c.weight < 0, p.inh_ratio, 1.0)
    w *= scale(c, p)[c.post]
    mod = np.where(c.modulatory, p.modulatory, 1.0)
    nsp = _kernel(
        c.ptr, c.post, w, consts, frozen, mod, release, np.exp(-p.dt / tau_rec), p.steps(p.delay),
        p.refractory_input == "accumulate", force_ptr, force_nrn, steps, out_step, out_nrn,
    )  # fmt: skip
    kept = min(nsp, SPIKE_CAP)
    return Spikes(
        out_step[:kept] * p.dt - BASELINE_MS, out_nrn[:kept].copy(), c.n, censored=nsp > SPIKE_CAP
    )


def membrane(  # noqa: PLR0913 - the record, the neuron and the duration
    c: Connectome, p: Params, spikes: Spikes, i: int, steps: int, *, stimulated: bool = False
) -> np.ndarray:
    """Neuron i's voltage per step from the trial's start, replayed from `spikes` in the
    kernel's step order, through the baseline before it."""
    # Recorded spikes onto i land `delay` later with their factor and i's own reset and freeze
    # it, so the replay is exact for `run`; a spike step reads the crossing, before reset.
    edges = np.flatnonzero(c.post == i)
    onto = np.zeros(c.n)
    w = c.weight[edges] * (p.gain * p.w_syn) * np.where(c.weight[edges] < 0, p.inh_ratio, 1.0)
    np.add.at(onto, np.searchsorted(c.ptr, edges, side="right") - 1, w * scale(c, p)[i])
    step = np.rint((spikes.t_ms + BASELINE_MS) / p.dt).astype(np.int64)
    total = p.steps(BASELINE_MS) + steps
    hit = onto[spikes.neuron] != 0
    nrn, at = spikes.neuron[hit], step[hit]
    factor = np.where(c.modulatory[nrn], p.modulatory, 1.0)
    release, tau_rec = depression(c, p)
    ad = np.exp(-p.dt / tau_rec)
    last = {}  # each sender's release resource at each of its spikes
    for q in np.lexsort((at, nrn)):
        j = nrn[q]
        if release[j]:
            t_prev, x = last.get(j, (at[q], 1.0))
            x = 1.0 - (1.0 - x) * ad[j] ** (at[q] - t_prev)
            factor[q] *= x
            last[j] = at[q], x * (1.0 - release[j])
    delay = p.steps(p.delay)
    inc = np.bincount(at + delay, onto[nrn] * factor, minlength=total + delay)
    own = np.zeros(total + delay, bool)
    own[step[spikes.neuron == i]] = True
    am, ag = np.exp(-p.dt / p.tau_m), np.exp(-p.dt / p.tau_s)
    coupling = p.tau_s / (p.tau_m - p.tau_s) * (am - ag)
    accumulate = p.refractory_input == "accumulate"
    frozen = 0 if stimulated else p.steps(p.refractory)
    v, g, ref = p.v_rest, 0.0, 0
    out = np.empty(total)
    for t in range(total):
        if ref > 0:
            ref -= 1
        if ref > 0:
            if accumulate:
                g *= ag
        else:
            v = p.v_rest + (v - p.v_rest) * am + g * coupling
            g *= ag
        out[t] = v
        if accumulate or ref == 0:
            g += inc[t]
        if own[t]:
            v, g, ref = p.v_reset, 0.0, frozen
    return out[p.steps(BASELINE_MS) :]


# The kernels take flat arrays and a constants tuple, which is what numba compiles well.


@njit(parallel=True, cache=True)
def _integrate(v, g, x, ref, consts, ad, accumulate, scratch, cnt, spk):  # noqa: PLR0913 - numba takes flat arrays
    """Advance every unfrozen neuron one exact step; return the count of threshold crossings."""
    v_rest, v_th, _, am, ag, coupling = consts
    n = v.size
    chunk = (n + CHUNKS - 1) // CHUNKS
    for ci in prange(CHUNKS):
        lo = ci * chunk
        k = 0
        for i in range(lo, min(lo + chunk, n)):
            x[i] = 1.0 - (1.0 - x[i]) * ad[i]  # release resource recovers every step, frozen or not
            if ref[i] > 0:  # ref counts steps until integration resumes; frozen while > 0 after
                ref[i] -= 1
                if ref[i] > 0:
                    if accumulate:
                        g[i] *= ag
                    continue
            vi = v_rest + (v[i] - v_rest) * am + g[i] * coupling
            g[i] *= ag
            v[i] = vi
            if vi > v_th:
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
def _deliver(ptr, post, w, g, ref, accumulate, senders, factors):  # noqa: PLR0913 - numba takes flat arrays
    """Add each sender's weights times its spike's factor to g; a frozen target may drop it."""
    for q in range(senders.size):
        i, f = senders[q], factors[q]
        for e in range(ptr[i], ptr[i + 1]):
            j = post[e]
            if accumulate or ref[j] == 0:
                g[j] += w[e] * f


@njit(cache=True)
def _kernel(  # noqa: PLR0913 - numba takes flat arrays
    ptr, post, w, consts, frozen, mod, release, ad, delay, accumulate, force_ptr, force_nrn,
    steps, out_step, out_nrn,
):  # fmt: skip
    """Brian2's step order: integrate, threshold, deliver delayed spikes, reset."""
    # A spike at step k holds v for steps k+1 .. k+R-1 (R = refractory/dt). Without accumulate g
    # is held too and input is dropped, as Brian2's `unless refractory` gates the synaptic write.
    v_reset, v_th = consts[2], consts[1]
    n = frozen.size
    v = np.full(n, consts[0])
    g = np.zeros(n)
    x = np.ones(n)
    ref = np.zeros(n, np.int32)
    scratch, spk = np.empty(n, np.int32), np.empty(n, np.int32)
    cnt = np.zeros(CHUNKS, np.int32)
    ring = delay + 1
    queue = np.empty((ring, n), np.int32)  # spikers per slot, with the factor each spike carries
    queue_x = np.empty((ring, n))
    qn = np.zeros(ring, np.int32)
    nsp = 0
    for t in range(steps):
        if nsp > out_step.size:  # over SPIKE_CAP: the run is censored here, so stop paying
            return nsp
        ns = _integrate(v, g, x, ref, consts, ad, accumulate, scratch, cnt, spk)
        for q in range(force_ptr[t], force_ptr[t + 1]):
            i = force_nrn[q]
            if not v[i] > v_th:  # a forced neuron that also crossed threshold spikes once
                spk[ns] = i
                ns += 1
        slot = t % ring
        _deliver(
            ptr, post, w, g, ref, accumulate, queue[slot, : qn[slot]], queue_x[slot, : qn[slot]]
        )
        qn[slot] = 0
        fut = (t + delay) % ring
        for q in range(ns):
            i = spk[q]
            v[i] = v_reset
            g[i] = 0.0
            ref[i] = frozen[i]
            queue[fut, qn[fut]] = i
            queue_x[fut, qn[fut]] = x[i] * mod[i]
            x[i] *= 1.0 - release[i]
            qn[fut] += 1
            if nsp < out_step.size:
                out_step[nsp] = t
                out_nrn[nsp] = i
            nsp += 1
    return nsp
