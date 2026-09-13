"""Conductance LIF on a Connectome: numba kernel with Brian2's step order and refractory rules."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numba import config, njit, prange, set_num_threads

if TYPE_CHECKING:
    from collections.abc import Sequence

    from connectome import Connectome

SPIKE_CAP = 20_000_000
# Input synapses of the ipsilateral GF (16,051), the cell the input-resistance rule is
# anchored at: R_i = R_REF (SIZE_REF / in_synapses_i) ** size_power.
SIZE_REF = 16_000.0
CHUNKS = 256  # parallel integration writes spikers into disjoint per-chunk scratch ranges
# The integration pass barriers every 0.1 ms step, so a thread sharing a core with anything
# else stalls all of them. Two cores free: 0.38 s per simulated s against 0.59 with all 16.
set_num_threads(max(1, config.NUMBA_NUM_THREADS - 2))

# Synapses are conductances with reversal potentials (research/physiology-by-family.md
# "Conductances"). E_E: the one fly measurement of the nicotinic reversal is +8.9 +- 1.7 mV in
# culture (Su and O'Dowd 2003, n 9); models use -10 from a textbook; 0 is between. E_I: GABA
# hyperpolarises PNs to -56 +- 2 mV from threshold in vivo, near E_Cl (Wilson and Laurent
# 2005, n 10), a bound; -60 is the value missing-mechanisms.md row 2 carries. G_SYN: nS per
# synaptic contact, Tobin 2017's compartment-model value that gives 5 mV unitary EPSPs in DM6
# PNs; Moreno-Sanchez 2024's 0.27 is a 25-site model parameter and Nagel 2015's 0.28 a whole
# ORN, so neither is per contact. `gain` scales it. R_REF: the GF's input resistance, 50 to
# 100 MOhm (Lehnert 2013, quoted by Jang 2023), in GOhm, so R_i G_SYN is dimensionless.
E_E, E_I = 0.0, -60.0  # mV
G_SYN = 0.1  # nS
R_REF = 0.075  # GOhm
TAU_MOD = 1000.0  # ms: the modulatory state m decays with this; nothing reads m until step 10
V_GRADED = 10.0  # mV: a graded cell's rectified drive at which one block event is one spike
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
# Spike threshold in mV per family, read, never fit; every other family takes `Params.v_th`.
# The KC classes are Inada 2017 Fig 2C (held near -60, junction potential uncorrected, as
# Shiu's frame is); the LN is Wilson and Laurent 2005 (n 10). PN and GF thresholds are
# assumed in their papers, never measured (research/physiology-by-family.md "Excitability").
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
    ("type", "HSE"): 4.9, ("type", "HSN"): 4.9, ("type", "HSS"): 4.9,  # Cuntz 2013 Table 3, n 14
    ("type", "MBON14"): 16.06,  # Hafez 2023 Table 1, MBON-a3, n 5
}  # fmt: skip
# Graded cells: no threshold, one factor event per delay block.
GRADED = {("type", "APL"): 1.0}
# Recorded somatic input resistance in MOhm per family, and the family's MaleCNS selector,
# the read behind `size_power` (`resistance_fit`); the GF is the anchor at R_REF.
R_IN = {
    "GF": (("type", "DNp01"), 75.0),  # Lehnert 2013, 50 to 100, no n
    "PN DM1": (("type", "DM1_lPN"), 598.0),  # Gouwens and Wilson 2009, n 14
    "KC a/b": (("type", "KCab-m"), 10900.0),  # Inada 2017 Fig 2A, n 24, digitized
    "KC a'/b'": (("type", "KCa'b'-m"), 11500.0),  # Inada 2017 Fig 2A, n 19
    "KC g": (("type", "KCg-m"), 9400.0),  # Inada 2017 Fig 2A, n 33
    "T4": (("type", "T4a"), 5280.0),  # Groschner 2022, +- 0.12 GOhm
    "HS": (("type", "HSE"), 205.0),  # Cuntz 2013 Table 3, n 14
    "E-PG": (("type", "EPG"), 2300.0),  # Currier 2020 Table 1, n 4
    "P-EN1": (("type", "PEN_a(PEN1)"), 2520.0),  # Currier 2020, n 4
    "P-EN2": (("type", "PEN_b(PEN2)"), 3300.0),  # Currier 2020, n 6
    "MBON-a3": (("type", "MBON14"), 926.0),  # Hafez 2023, n 5
    "DNp03": (("type", "DNp03"), 281.0),  # Croke 2026, n 3
    "LN": (("class", "ALLN"), 2000.0),  # Wilson and Laurent 2005, 1 to 4 GOhm, n 7
}
R2_NEEDED = 0.9  # the log-log fit's R2 below which `size_power` stays at SIZE_POWER
SIZE_POWER = 0.93  # step 7c's exponent, the fallback; `resistance_fit` reports the read one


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
    # The input-resistance rule's exponent (`resistance`) and the release resource a spike
    # carries, x_i, for the families DEPRESSION does not name.
    size_power: float = SIZE_POWER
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
    """One `run` call as data: the graph, its Params, duration, stimuli, seed and the neurons
    whose voltage is recorded every step of the trial."""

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


def resistance(c: Connectome, p: Params) -> np.ndarray:
    """Input resistance in GOhm per neuron, R_REF (SIZE_REF / in_synapses) ** size_power;
    R_REF for a neuron without input."""
    out = np.full(c.n, R_REF)
    has = c.in_synapses > 0
    out[has] = R_REF * (SIZE_REF / c.in_synapses[has]) ** p.size_power
    return out


def resistance_fit(c: Connectome) -> tuple[float, float, list[str]]:
    """The exponent a log-log fit of R_IN against each family's median input synapses reads,
    its R2, and one line per family; the rule is SIZE_POWER unless R2 reaches R2_NEEDED."""
    names, r_in, syn = [], [], []
    for name, (key, mohm) in R_IN.items():
        idx = np.flatnonzero(by_family(c, {key: 1.0}, 0.0))
        if idx.size:
            names.append(name)
            r_in.append(mohm)
            syn.append(float(np.median(c.in_synapses[idx])))
    x, y = np.log(SIZE_REF / np.array(syn)), np.log(np.array(r_in) / (R_REF * 1000))
    power, offset = np.polyfit(x, y, 1)
    fit = power * x + offset
    r2 = 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    lines = [
        f"  {name:9s} {mohm:8.0f} MOhm at {s:7.0f} input synapses; the rule at {SIZE_POWER}: "
        f"{R_REF * 1000 * (SIZE_REF / s) ** SIZE_POWER:8.0f}"
        for name, mohm, s in zip(names, r_in, syn, strict=True)
    ]
    return float(power), float(r2), lines


def rules(c: Connectome, p: Params) -> dict[str, np.ndarray]:
    """Every per-neuron array the kernels read, in the GPU table's field order."""
    release, tau_rec = depression(c, p)
    tau_m = by_family(c, TAU_M, p.tau_m)
    return {
        "r": resistance(c, p),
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


SPARSE = 0.05  # a per-step probability under this draws counts then positions, else every step


def _sparse(rng: np.random.Generator, prob: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Each neuron's spike count, binomial over `steps` at its probability, at distinct steps:
    collisions are redrawn, so the process is the dense draw's."""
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
    # A stimulus at one rate draws each neuron's spike count, binomial over its steps, then
    # the steps themselves: the spontaneous drive is 4,000 cells over a whole run, and a draw
    # per cell and step is 600M numbers. A per-ms rate array takes the dense draw. Two stimuli
    # on one neuron (its spontaneous rate under a forced train) may draw the same step, as may
    # two of one neuron's draws; a neuron spikes once per step, so the duplicates go.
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


def conductances(c: Connectome, p: Params) -> np.ndarray:
    """Per edge, the conductance a spike adds in nS, signed: float32 weight times gain times
    G_SYN, times inh_ratio when inhibitory. Both kernels multiply in this float order."""
    return c.weight * (p.gain * G_SYN) * np.where(c.weight < 0, p.inh_ratio, 1.0)


def run(  # noqa: PLR0913 - the graph, its params, the trial and what to record
    c: Connectome, p: Params, duration_ms: float, *, stimuli: Sequence[Stimulus] = (),
    seed: int = 0, probe: Sequence[int] = (),
) -> Spikes:  # fmt: skip
    """`duration_ms` of `stimuli` after the baseline, on this process's kernel."""
    return simulate(c, p, *forced(c, stimuli, duration_ms), seed, probe)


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
    consts = (p.v_rest, p.v_reset, np.exp(-p.dt / p.tau_s), E_E, E_I, np.exp(-p.dt / TAU_MOD))
    table = np.stack(list(rules(c, p).values()), 1)
    out_step, out_nrn = np.empty(SPIKE_CAP, np.int32), np.empty(SPIKE_CAP, np.int32)
    probe = np.asarray(probe, np.int32)
    trial0 = p.steps(BASELINE_MS)
    v_out = np.empty((probe.size, steps - trial0))
    nsp = _kernel(
        c.ptr, c.post, conductances(c, p), c.modulatory, consts, table, frozen, p.steps(p.delay),
        p.refractory_input == "accumulate", force_ptr, force_nrn, steps, out_step, out_nrn,
        probe, trial0, v_out,
    )  # fmt: skip
    kept = min(nsp, SPIKE_CAP)
    return Spikes(
        out_step[:kept] * p.dt - BASELINE_MS, out_nrn[:kept].copy(), c.n, nsp > SPIKE_CAP,
        v_out if probe.size else None,
    )


# The kernels take flat arrays and a constants tuple, which is what numba compiles well.
# table columns: r, v_th, am, dt_tau, release, ad, graded (lif.rules).


@njit(parallel=True, cache=True)
def _integrate(  # noqa: PLR0913 - numba takes flat arrays
    v, ge, gi, m, x, ref, consts, table, accumulate, scratch, cnt, spk
):  # fmt: skip
    """Advance every unfrozen neuron one step, exponential Euler with the conductances frozen
    within it; return the count of threshold crossings."""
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
            if vi > table[i, 1] and table[i, 6] == 0.0:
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
    """Add each sender's conductances times its event's factor to the targets' ge or gi, or
    to the pending modulatory input from a MODULATORY sender; a frozen target may drop it."""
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
    """Brian2's step order: integrate, threshold, deliver delayed events, reset. A graded cell
    pushes one event per delay block at the block's first step; the block's modulatory input
    lands in m at its last step."""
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
        ns = _integrate(v, ge, gi, m, x, ref, consts, table, accumulate, scratch, cnt, spk)
        for q in range(force_ptr[t], force_ptr[t + 1]):
            i = force_nrn[q]
            if not v[i] > table[i, 1]:  # a forced neuron that also crossed threshold spikes once
                spk[ns] = i
                ns += 1
        if t >= trial0:
            for q in range(probe.size):
                v_out[q, t - trial0] = v[probe[q]]
        slot = t % ring
        _deliver(
            ptr, post, w, modulatory, ge, gi, pending, ref, accumulate, queue[slot, : qn[slot]],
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
