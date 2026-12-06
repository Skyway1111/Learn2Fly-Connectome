"""Step 9: the antennal lobe under three inhibition mechanisms, then the controller."""

# ruff: noqa: T201 - the printed tables are the report
# file-length-ok: the local experiment, the static read and the controller share one home

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly import DATA
from learn2fly.core import connectome, lif, model_identity, parallel
from learn2fly.core.lif import Stimulus

if TYPE_CHECKING:
    from collections.abc import Iterator

AL_CLASSES = ["ALPN", "ALLN", "ALIN", "ALON"]
ORN = ("class", "olfactory")
# The ROUTES settings compared (9b, then 15a): the fast conductance alone, with the postsynaptic
# GABA-B rows, with the presynaptic row on the ORN terminals, and with all of them, as the fly.
MECHANISMS = {  # sightline-ok: 26 - the members are GABA_B_ROUTES' rows split by their target
    "fast": {},
    "postsynaptic": {k: v for k, v in lif.GABA_B_ROUTES.items() if k[1] != ORN},
    "presynaptic": {k: v for k, v in lif.GABA_B_ROUTES.items() if k[1] == ORN},
    "all": dict(lif.GABA_B_ROUTES),
}
# Kazama and Wilson 2008: the unitary ORN-to-PN EPSP, 6.19 +- 0.45 mV, flat across glomeruli;
# the physiological gain is the one at which a DM6 PN reads it (`physiological_gain`).
EPSP_MV = 6.19
EPSP_SEM = 0.45
GLOMERULUS = "DM6"
ORN_TO_PN = (ORN, ("class", "ALPN"))  # the ROUTES row the ORN synapse's share sits on
# The grid stays on 9e's physiological gain, whose half is the network gain, 1/2 the
# confirmatory point and the rest a labelled scan; the ORN route rides ROUTES at every point.
GRID_GAIN = 2 * lif.NETWORK_GAIN
# Kazama and Wilson 2008's rows for the ORN synapse's fast resource (`kazama_synapse`): DM4's
# uEPSC evoked at 4 Hz over the rested one, and Fig 8F's 20 Hz curve (`build_kazama.py`).
KAZAMA_TARGETS = f"{DATA}/kazama-2008/resting.parquet"
RESTING_HZ = 4.0
DEFAULT_SETTING = "K"  # the ORN_SYNAPSE row in force; the pins are derived under it
SEM_FLOOR = 0.04  # a Fig 8F whisker inside its marker reads 0; the marker's own half-height
# Gouwens and Wilson 2009: the PN's rest without ORN input, -65 mV corrected, -52 uncorrected,
# with their in-vivo spread of 5 mV as the bar; withheld.
NO_INPUT_REST_MV, NO_INPUT_SPREAD_MV = -52.0, 5.0
# Turner 2008 Fig 3F: the PN spontaneous rate, 4.6 +- 4.2 Hz, n 37; withheld.
TURNER_HZ = (4.6, 4.2)
# Nagel 2015's model PN, tau_m 5 ms for a 50 ms unitary EPSP half-width: the labelled
# alternative to Gouwens and Wilson's fitted constant (--tau-m 5), never an acceptance value.
TAU_M_NAGEL = 5.0
GRID = (1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)  # fractions of the physiological gain, fixed
# Two fractions between the grid's 1/4 and 1/2, where the reviewer's runs passed the gate: read
# beside the grid and labelled exploratory, never confirmatory.
EXPLORATORY = (5 / 16, 3 / 8)
# The recorded rest: every uniglomerular PN 1 to 5 Hz (Kazama and Wilson 2009), read as the
# cholinergic PNs' median; LN 2.3 to 4.6 (Wilson and Laurent 2005, Nagel and Wilson 2016), the mean.
REST_HZ = {"ALPN": (1.0, 5.0), "ALLN": (2.3, 4.6)}
EPN = (("class", "ALPN"), ("nt", "acetylcholine"))  # the uniglomerular PNs' transmitter
LN_REST_HZ = (2.3 + 4.6) / 2  # the mean of the two LN recordings, PRE_HALF's rate
# Kazama and Wilson 2008 Fig 8D to 8F: nerve pulses at 7 Hz for 4 s, then 20 Hz for 500 ms; the
# tenth test EPSC over the first, 0.35 +- 0.1 by eye from Fig 8F's 20 Hz curve; a calibration row.
CONDITION_HZ, CONDITION_MS = 7.0, 4000.0
TRAIN_HZ, TRAIN_MS, TRAIN_N = 20.0, 500.0, 10
TRAIN_TENTH = 0.35
TRAIN_GLOMERULUS = "VM2"
EPSC_HOLD_MV, EPSC_PEAK_MS = -65.0, 0.6  # Kazama Methods and Supplement: peak averaging window
REST_MS, T0_MS = 500.0, 100.0
SEEDS = 3
# Bhandawat 2007 Fig 6a: the PN's peak 100 ms rate against its ORNs' for seven glomeruli, the
# withheld local target; the model is driven at these ORN rates for 500 ms.
TRANSFORM_GLOMERULI = ["DL1", "DM1", "DM2", "DM3", "DM4", "VA2", "VM2"]
TRANSFORM_HZ = (0.0, 25.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0)
TRANSFORM_MS = 500.0
PEAK_MS = 100.0
# Hallem and Carlson 2006's rates for the mixture's odour per MaleCNS ORN type (build_odour.py)
ODOUR_TARGETS = f"{DATA}/hallem-2006/odour.parquet"
# The withheld transform, digitized after the prediction was committed, and the score fixed with
# it: r above TRANSFORM_R and RMS under TRANSFORM_RMS of the range.
TRANSFORM_TARGETS = f"{DATA}/bhandawat-2007/transform.parquet"
TRANSFORM_R = 0.8
TRANSFORM_RMS = 1 / 3


@contextlib.contextmanager
def routes(table: dict) -> Iterator[None]:
    """`lif.ROUTES` set to `table` for the block; `lif.routed` follows it."""
    kept = lif.ROUTES
    lif.ROUTES = table
    try:
        yield
    finally:
        lif.ROUTES = kept


@contextlib.contextmanager
def setting(c: connectome.Connectome, name: str, tau_m: float | None) -> Iterator[None]:
    """DEPRESSION's ORN row at `lif.ORN_SYNAPSE[name]` and the PN's tau_m, for the block."""
    # The route's gain is derived under the setting, since a narrower membrane needs less
    # conductance for the same 6.19 mV peak; the pinned ORN_PN_GAIN is the default setting's.
    kept = lif.DEPRESSION, lif.FAMILIES, lif.ROUTES, lif.ORN_PN_GAIN
    lif.DEPRESSION = lif.DEPRESSION | {ORN: lif.ORN_SYNAPSE[name]}
    if tau_m is not None:
        row = lif.FAMILIES[("class", "ALPN")]
        lif.FAMILIES = lif.FAMILIES | {("class", "ALPN"): (*row[:3], tau_m)}
    try:
        if name != DEFAULT_SETTING or tau_m is not None:
            lif.ORN_PN_GAIN = physiological_gain(c)
            lif.ROUTES = lif.ROUTES | {ORN_TO_PN: lif.orn_shares()}
        yield
    finally:
        lif.DEPRESSION, lif.FAMILIES, lif.ROUTES, lif.ORN_PN_GAIN = kept


def periodic(release: float, tau_rec: float, hz: float) -> float:
    """The release resource before each pulse of an infinite periodic train."""
    e = np.exp(-1000 / hz / tau_rec)
    return (1 - e) / (1 - (1 - release) * e)


def train_curve(
    release: float, tau_rec: float, hz: float = TRAIN_HZ, n: int = TRAIN_N
) -> np.ndarray:
    """Kazama's protocol from rest: 7 Hz for 4 s, then `n` pulses at `hz`, each over the first."""
    pulses = [*np.arange(0, CONDITION_MS, 1000 / CONDITION_HZ),
              *(CONDITION_MS + np.arange(n) * 1000 / hz)]  # fmt: skip
    x, t, seen = 1.0, 0.0, []
    for at in pulses:
        x = 1 - (1 - x) * np.exp(-(at - t) / tau_rec)
        seen.append(x)
        x *= 1 - release
        t = at
    return np.array(seen[-n:]) / seen[-n]


def scalar_rows(obs: pd.DataFrame) -> pd.DataFrame:
    """KAZAMA_TARGETS' one-number rows: no train time, no holding potential; unique keys."""
    return obs[obs.t_ms.isna() & obs.v_mv.isna()]


def kazama_rows() -> tuple[tuple[float, float], pd.DataFrame]:
    """DM4's 4 Hz resting depression with its bar, and Fig 8F's 20 Hz curve past the first."""
    obs = pd.read_parquet(KAZAMA_TARGETS)
    at = scalar_rows(obs).set_index(["observable", "glomerulus"])
    evoked, rested = at.loc[("evoked 4 Hz EPSC", "")], at.loc[("uEPSC", "DM4")]
    x4 = evoked.value / rested.value
    bar = x4 * np.hypot(evoked["sem"] / evoked.value, rested["sem"] / rested.value)
    curve = obs[(obs.observable == f"train {TRAIN_HZ:.0f} Hz") & (obs.t_ms > 0)]
    curve = curve.assign(value=curve.value / 100, sem=(curve["sem"] / 100).clip(lower=SEM_FLOOR))
    return (float(x4), float(bar)), curve.sort_values("t_ms")


def kazama_synapse() -> tuple[float, float]:
    """The fast resource's (release, tau_rec) by least squares on `kazama_rows`, bars as weights."""
    from scipy.optimize import minimize  # noqa: PLC0415 - one solve

    (x4, bar), curve = kazama_rows()
    pulses = np.rint(curve.t_ms.to_numpy() / (1000 / TRAIN_HZ)).astype(int)

    def loss(q: np.ndarray) -> float:
        release, tau_rec = np.exp(q)
        if not 0 < release < 1:
            return np.inf
        model = train_curve(release, tau_rec)[pulses]
        rest = ((periodic(release, tau_rec, RESTING_HZ) - x4) / bar) ** 2
        train = (model - curve.value.to_numpy()) / curve["sem"].to_numpy()
        return float(rest + (train**2).sum())

    res = minimize(loss, np.log(lif.ORN_SYNAPSE["A"][:2]), method="Nelder-Mead",
                   options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 4000})  # fmt: skip
    release, tau_rec = np.exp(res.x)
    return float(release), float(tau_rec)


def bounded(
    c: connectome.Connectome, inside: np.ndarray
) -> tuple[connectome.Connectome, np.ndarray, float]:
    """`inside`'s cells with their presynaptic cells as a silent boundary: subgraph, rows, share."""
    # The boundary keeps its synapses onto the circuit and loses its own inputs, so it fires
    # only when forced; `share` is the fraction of the circuit's input synapses it supplies.
    pre = c.pre
    onto = inside[c.post]
    outside = onto & ~inside[pre]
    boundary = np.unique(pre[outside])
    idx = np.union1d(np.flatnonzero(inside), boundary)
    sub = c.subgraph(idx)
    rows = np.searchsorted(idx, boundary)
    quiet = np.zeros(sub.n, bool)
    quiet[rows] = True
    weight = np.where(quiet[sub.post], np.float32(0), sub.weight)
    share = float(np.abs(c.weight[outside]).sum() / np.abs(c.weight[onto]).sum())
    return replace(sub, weight=weight), rows, share


def antennal_lobe(c: connectome.Connectome) -> tuple[connectome.Connectome, np.ndarray, float]:
    """The lobe with its presynaptic cells as a forced boundary: subgraph, boundary rows, share."""
    return bounded(c, c.neurons["class"].isin([*AL_CLASSES, ORN[1]]).to_numpy())


def synapses_per_orn(
    c: connectome.Connectome, glomerulus: str = GLOMERULUS, pn_type: str | None = None
) -> float:
    """The median synapses one of the glomerulus's ORNs puts on one of its uniglomerular PNs."""
    pn = c.select([f"{glomerulus}_adPN" if pn_type is None else pn_type])
    orn = c.select([f"ORN_{glomerulus}"])
    on = np.zeros(c.n, bool)
    on[pn] = True
    counts = []
    for i in orn:
        e = slice(c.ptr[i], c.ptr[i + 1])
        counts.extend(np.abs(c.weight[e][on[c.post[e]]]).tolist())
    return float(np.median(counts))


def unitary_waveform(
    c: connectome.Connectome, p: lif.Params, glomerulus: str = GLOMERULUS, *,
    orn_gain: float | None = None, leak: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:  # fmt: skip
    """One ORN spike on a PN at its leak, no network: nS and mV per step, and the leak."""
    # The ORN synapse at `orn_gain` (the route's own gain, p.gain times its ROUTES share when
    # None) split between ge and gs by `lif.orn_shares`, with x = x2 = 1: Kazama's prep.
    pn = c.select([f"{glomerulus}_adPN"])[0]
    r = lif.resistance(c)[pn]
    rest, _, _, tau_m = (column[pn] for column in lif.operating_point(c, p))
    rest = rest if leak is None else leak
    tau_s = lif.by_family(c, lif.TAU_S, p.tau_s)[pn]
    fast, slow = lif.orn_shares(tau_s)
    g = synapses_per_orn(c, glomerulus) * lif.G_SYN
    g *= p.gain * (fast + slow) if orn_gain is None else orn_gain
    ge, gs = g * fast / (fast + slow), g * slow / (fast + slow)
    tau_gs = lif.by_family(c, lif.GS, lif.TAU_GS)[pn]
    ag, ags, am = (np.exp(-p.dt / tau) for tau in (tau_s, tau_gs, tau_m))
    v, conductance, voltage = rest, [], []
    for _ in range(p.steps(10 * max(tau_m, tau_s, tau_gs))):
        total = r * (ge + gs)
        v_inf = (rest + total * lif.E_E) / (1 + total)
        v = v_inf + (v - v_inf) * am * np.exp(-p.dt / tau_m * total)
        conductance.append(ge + gs)
        voltage.append(v)
        ge, gs = ge * ag, gs * ags
    return np.array(conductance), np.array(voltage), float(rest)


def unitary_epsp(
    c: connectome.Connectome, p: lif.Params, glomerulus: str = GLOMERULUS, *,
    orn_gain: float | None = None, leak: float | None = None,
) -> float:  # fmt: skip
    """The peak mV one ORN spike makes in a PN at its leak, both components, no network."""
    _, v, rest = unitary_waveform(c, p, glomerulus, orn_gain=orn_gain, leak=leak)
    return float(v.max() - rest)


def physiological_gain(c: connectome.Connectome, p: lif.Params | None = None) -> float:
    """The ORN synapse's gain at which `unitary_epsp` reads EPSP_MV, the leak solved under it."""
    # The leak is the recorded rest minus the ORN route's drive, linear in the route's share, so
    # two reads give it at any share; the network stays at p.gain, the ROUTES row carries the ratio.
    p = p or lif.Params(gain=lif.NETWORK_GAIN)
    pn = c.select([f"{GLOMERULUS}_adPN"])[0]
    fast, slow = lif.orn_shares(lif.by_family(c, lif.TAU_S, p.tau_s)[pn])
    at = []
    for share in (0.0, 1.0):  # the route off, and at the pinned gain p.gain (fast + slow)
        with routes(lif.ROUTES | {ORN_TO_PN: (share * fast, share * slow)}):
            at.append(lif.operating_point(c, p)[0][pn])
    pinned = p.gain * (fast + slow)
    leak = lambda gain: at[0] + (at[1] - at[0]) * gain / pinned  # noqa: E731 - a local alias
    lo, hi = 1e-4, 10.0
    for _ in range(50):
        mid = np.sqrt(lo * hi)
        over = unitary_epsp(c, p, orn_gain=mid, leak=leak(mid)) > EPSP_MV
        lo, hi = (lo, mid) if over else (mid, hi)
    return float(np.sqrt(lo * hi))


def print_pins(c: connectome.Connectome) -> bool:
    """The ORN synapse's pins against their derivation: the resource, the gain, the shares."""
    release, tau_rec = kazama_synapse()
    pinned = lif.ORN_SYNAPSE[DEFAULT_SETTING][:2]
    (x4, bar), curve = kazama_rows()
    got = train_curve(release, tau_rec)
    print(f"the ORN synapse's fast resource on Kazama's prep: release {release:.4f} per spike, "
          f"recovering over {tau_rec:.1f} ms (lif.ORN_SYNAPSE['{DEFAULT_SETTING}'] {pinned}); "
          f"DM4 at {RESTING_HZ:.0f} Hz rests at {periodic(release, tau_rec, RESTING_HZ):.3f} "
          f"against {x4:.3f} +- {bar:.3f}; Fig 8F's 20 Hz train "
          + " ".join(f"{v:.2f}" for v in got)
          + " against " + " ".join(f"{v:.2f}" for v in curve.value)
          + f"; checks: the 7 Hz steady state {periodic(release, tau_rec, CONDITION_HZ):.2f} "
          f"(the text: about 0.6), the 15 Hz eighth "
          f"{train_curve(release, tau_rec, 15.0, 8)[-1]:.2f}, the release probability "
          f"{release:.2f} against Fig 5C's 0.79")  # fmt: skip
    ok = all(abs(a - b) < 1e-3 * b for a, b in zip((release, tau_rec), pinned, strict=True))
    gain = physiological_gain(c)
    fast, slow = lif.orn_shares()
    print(f"the ORN synapse: unitary EPSP {EPSP_MV} mV in a {GLOMERULUS} PN at the route gain "
          f"{gain:.5f} (lif.ORN_PN_GAIN {lif.ORN_PN_GAIN}), {gain / lif.NETWORK_GAIN:.3f} times "
          f"the network's {lif.NETWORK_GAIN}; the slow component's charge share "
          f"{lif.ORN_SLOW_CHARGE} on {lif.GS[('class', 'ALPN')]:.0f} ms puts the increments at "
          f"{fast / (fast + slow):.4f} fast and {slow / (fast + slow):.4f} slow, the ROUTES row "
          f"({fast:.4f}, {slow:.4f}); PRE_HALF {lif.PRE_HALF} ({pre_half(c):.3f} from the median "
          f"terminal)")  # fmt: skip
    ok &= abs(gain - lif.ORN_PN_GAIN) < 1e-3 * lif.ORN_PN_GAIN
    print(f"  pins {'match' if ok else 'DRIFT: re-pin lif.ORN_SYNAPSE and lif.ORN_PN_GAIN'}")
    return ok


def pre_half(c: connectome.Connectome) -> float:
    """nS per unit gain of slow conductance on the median ORN terminal under the LN rest rate."""
    orn = lif.by_family(c, {ORN: 1.0}, 0.0) > 0
    gaba = (c.neurons.nt == "gaba").to_numpy()
    with routes(lif.ROUTES | MECHANISMS["presynaptic"]):
        slow = np.abs(lif.routed(c)[1])
    onto = np.bincount(c.post, slow * gaba[c.pre], c.n)[orn]
    tau = lif.by_family(c, lif.GABA_B, lif.TAU_GB)[orn]
    return float(np.median(onto * lif.G_SYN * tau / 1000 * LN_REST_HZ))


def probe_graph(c: connectome.Connectome) -> connectome.Connectome:
    """`c` with every ORN silent, Kazama and Wilson's prep: antennae removed, the nerve pulsed."""
    # The pulsed ORN's resources stay full and the PN sits at its leak, the no-input rest.
    own = np.where(lif.family(c, ORN), 0.0, np.nan)
    return replace(c, neurons=c.neurons.assign(spontaneous_hz=own))


def pulses(orn: np.ndarray, p: lif.Params, t0: float, hz: float, ms: float) -> list[Stimulus]:
    """Regular nerve pulses on `orn` at `hz` for `ms` from `t0`, one forced spike each."""
    return [Stimulus(orn, 1000 / p.dt, t, t + p.dt) for t in t0 + np.arange(0, ms, 1000 / hz)]


def epsp_jobs(graph: connectome.Connectome, p: lif.Params, seed: int) -> list[lif.Job]:
    """Paired DM6 voltage probes: nothing and one nerve pulse."""
    # One probe graph serves every job, since a launch is per graph object (parallel.run_many).
    pn, orn = graph.select([f"{GLOMERULUS}_adPN"])[:1], graph.select([f"ORN_{GLOMERULUS}"])[:1]
    one = pulses(orn, p, T0_MS, 1000 / p.dt, p.dt)
    return [lif.Job(graph, p, T0_MS + 200, stimuli, seed, pn) for stimuli in ([], one)]


def read_epsps(spikes: list[lif.Spikes], p: lif.Params) -> tuple[float, float]:
    """The paired DM6 unitary EPSP's peak mV and its pre-pulse baseline."""
    base, one = (s.v[0] for s in spikes)
    at = p.steps(T0_MS)
    window = p.steps(min(60.0, 1000 / TRAIN_HZ))  # the peak within this of the pulse
    unitary = float((one - base)[at : at + window].max())
    return unitary, float(base[:at].mean())


def epsc_train(c: connectome.Connectome, p: lif.Params) -> np.ndarray:
    """VM2 event amplitudes in pA at -65 mV: 7 Hz for 4 s, then ten events at 20 Hz."""
    pn = c.select([f"{TRAIN_GLOMERULUS}_adPN"])[0]
    pre = c.pre
    edges = np.flatnonzero((c.post == pn) & np.isin(pre, c.select([f"ORN_{TRAIN_GLOMERULUS}"])))
    orn = pre[edges[0]]  # one connected axon, Kazama's minimal stimulation
    graph = probe_graph(c.subgraph(np.array([orn, pn])))
    src, dst = graph.select([f"ORN_{TRAIN_GLOMERULUS}"]), graph.select([f"{TRAIN_GLOMERULUS}_adPN"])
    graph = replace(graph, weight=np.where(graph.pre == src[0], graph.weight, np.float32(0)))
    model_identity.print_identity(graph, p)
    stimuli = pulses(src, p, T0_MS, CONDITION_HZ, CONDITION_MS)
    stimuli += pulses(src, p, T0_MS + CONDITION_MS, TRAIN_HZ, TRAIN_MS)
    # The clamp reads the probed ge and gs at the command potential: they do not depend on the
    # voltage on this isolated edge, and both cells are terminals, so no reset or drop touches them.
    run = lif.prepare(graph, p, stimuli, T0_MS + CONDITION_MS + TRAIN_MS, 0, dst)
    run = run._replace(stimulated=np.ones(graph.n, bool))
    current = -lif.clamp_current(lif.launch(graph, run)[0].g[0], EPSC_HOLD_MV)
    pulse = p.steps(T0_MS + CONDITION_MS) + np.arange(TRAIN_N) * p.steps(1000 / TRAIN_HZ)
    delay, average = p.steps(p.delay), max(1, p.steps(EPSC_PEAK_MS))
    # Each baseline is immediately before its stimulus, including earlier events' tails.
    return np.array([np.convolve(current[t + delay + 1 : t + 2 * delay + average + 2],
                                 np.ones(average) / average, mode="valid").max() - current[t]
                     for t in pulse])  # fmt: skip


def resting_depression(c: connectome.Connectome, p: lif.Params, hz: float) -> tuple[float, float]:
    """An ORN's steady release at `hz`, fast and charge-weighted: spontaneous over rested EPSC."""
    release, tau_rec, release2, tau_rec2 = (column[c.select([f"ORN_{GLOMERULUS}"])[0]]
                                            for column in lif.depression(c, p))  # fmt: skip
    x = 1 / (1 + release * hz / 1000 * tau_rec)
    x2 = 1 / (1 + release2 * hz / 1000 * tau_rec2)
    q = lif.ORN_SLOW_CHARGE if lif.ROUTES.get(ORN_TO_PN, (1, 0))[1] else 0.0
    return x, (1 - q) * x + q * x2


def rest_job(c: connectome.Connectome, p: lif.Params, seed: int) -> lif.Job:
    return lif.Job(c, p, REST_MS, [], seed)


def local(
    c: connectome.Connectome, gains: dict[str, float], seeds: int = SEEDS,
    mechanisms: dict[str, dict] | None = None,
) -> pd.DataFrame:  # fmt: skip
    """Per mechanism, gain and seed: PN rest per cell and per type, LN rest, the probe rows."""
    sub, _, _ = antennal_lobe(c)
    probe = probe_graph(sub)
    pn, ln = lif.family(sub, EPN), (sub.neurons["class"] == "ALLN").to_numpy()
    types = sub.neurons.type.to_numpy()[pn]  # the per-glomerulus read, Turner's spread
    rows = []
    for mechanism, table in (mechanisms or MECHANISMS).items():
        with routes(lif.ROUTES | table):
            plan, jobs = [], []
            for label, gain in gains.items():
                p = lif.Params(gain=gain)
                model_identity.print_identity(sub, p)
                model_identity.print_identity(probe, p)
                for seed in range(seeds):
                    plan.append((label, gain, seed))
                    jobs += [rest_job(sub, p, seed), *epsp_jobs(probe, p, seed)]
            got = parallel.run_many(jobs)
            # The isolated clamp current scales linearly with gain; its ratio is invariant.
            amplitudes = epsc_train(probe, lif.Params(gain=lif.NETWORK_GAIN))
            tenth = amplitudes[-1] / amplitudes[0]
        for k, (label, gain, seed) in enumerate(plan):
            rest, *paired = got[3 * k : 3 * k + 3]
            unitary, rest_mv = read_epsps(paired, lif.Params(gain=gain))
            window = (rest.t_ms >= 0) & (rest.t_ms < REST_MS)
            per = np.bincount(rest.neuron[window], minlength=sub.n) / (REST_MS / 1000)
            by_type = pd.Series(per[pn]).groupby(types).mean()
            rows.append((
                mechanism, label, gain, seed, per[pn].mean(), np.median(per[pn]),
                ((per[pn] >= REST_HZ["ALPN"][0]) & (per[pn] <= REST_HZ["ALPN"][1])).mean(),
                (per[pn] > 0).mean(), by_type.mean(), by_type.std(), per[ln].mean(), unitary,
                tenth, rest_mv, any(s.censored for s in (rest, *paired)),
            ))  # fmt: skip
    return pd.DataFrame(rows, columns=[
        "mechanism", "grid", "gain", "seed", "pn_hz", "pn_median", "pn_inside", "pn_active",
        "type_hz", "type_sd", "ln_hz", "epsp_mv", "tenth", "rest_mv", "censored",
    ])  # fmt: skip


def passes(row: pd.Series) -> bool:
    """The PN median and the LN mean inside the recorded spread and no run past a cap."""
    return bool(
        not row.censored
        and REST_HZ["ALPN"][0] <= row.pn_median <= REST_HZ["ALPN"][1]
        and REST_HZ["ALLN"][0] <= row.ln_hz <= REST_HZ["ALLN"][1]
    )


def print_local(
    c: connectome.Connectome, seeds: int = SEEDS, mechanisms: dict[str, dict] | None = None,
    fractions: tuple[float, ...] = GRID,
) -> pd.DataFrame:  # fmt: skip
    sub, rows, share = antennal_lobe(c)
    print(f"antennal lobe: {sub.n - rows.size:,} cells of {AL_CLASSES} and ORNs, {rows.size:,} "
          f"boundary cells forced at 0 Hz supplying {share:.1%} of the lobe's input synapses; "
          f"{sub.post.size:,} edges")  # fmt: skip
    phys = GRID_GAIN
    p = lif.Params(gain=lif.NETWORK_GAIN)
    print_leaks(c, p)
    x, weighted = resting_depression(c, p, RESTING_HZ)
    (x4, bar), _ = kazama_rows()
    print(f"resting depression at Kazama's {RESTING_HZ:.0f} Hz: the fast resource {x:.2f}, "
          f"charge-weighted {weighted:.2f}, against DM4's {x4:.2f} +- {bar:.2f}")  # fmt: skip
    gains = {f"{f:g}": f * phys for f in fractions}
    table = local(c, gains, seeds, mechanisms)
    print(f"\n  {'mechanism':13}{'gain':>8}{'PN Hz':>7}{'median':>7}{'in 1-5':>7}{'active':>7}"
          f"{'type':>7}{'sd':>6}{'LN Hz':>7}{'EPSP':>7}{'10th':>6}{'PN mV':>7}{'cens':>5}  PN "
          f"median in {REST_HZ['ALPN']}, per-type mean and sd against Turner's {TURNER_HZ}, LN "
          f"mean in {REST_HZ['ALLN']}, DM6 EPSP {EPSP_MV} +- {EPSP_SEM}, VM2 EPSC tenth "
          f"{TRAIN_TENTH} (individual peak, baseline subtracted, {EPSC_HOLD_MV:g} mV clamp), the "
          "PN mV is the input-removed probe, with its reference leak retained")  # fmt: skip
    mean = table.groupby(["mechanism", "grid"], sort=False).mean(numeric_only=True)
    for (mechanism, label), r in mean.iterrows():
        ok = passes(r)
        tail = "  <- the network gain" if label == "0.5" else ""
        print(f"  {mechanism:13s}{r.gain:8.4f}{r.pn_hz:7.2f}{r.pn_median:7.2f}{r.pn_inside:7.2f}"
              f"{r.pn_active:7.2f}{r.type_hz:7.2f}{r.type_sd:6.2f}{r.ln_hz:7.2f}{r.epsp_mv:7.2f}"
              f"{r.tenth:6.2f}{r.rest_mv:7.1f}{r.censored:5.0%}  {'pass' if ok else ''}"
              f"{tail}")  # fmt: skip
    if "0.5" in gains:
        verdict = {m: passes(mean.loc[(m, "0.5")]) for m in (mechanisms or MECHANISMS)}
        print("\n  at the network gain: " + ", ".join(
            f"{m} {'passes' if ok else 'fails'}" for m, ok in verdict.items()))  # fmt: skip
    return table


def print_leaks(c: connectome.Connectome, p: lif.Params) -> None:
    """The solved leak per recorded PN type, DM1's against Gouwens and Wilson's no-input rest."""
    leak, _, _, tau_m = lif.operating_point(c, p)
    dv, r = lif.depolarisation(c, p), lif.resistance(c)
    for t in ("DM1_lPN", f"{GLOMERULUS}_adPN", "DM4_adPN", "VM2_adPN"):
        idx = c.select([t])
        hz = lif.spontaneous(c)[c.select([f"ORN_{t.split('_')[0]}"])].mean()
        print(f"  {t:9s} {idx.size} cells at {np.median(r[idx]) * 1000:5.0f} MOhm, tau_m "
              f"{np.median(tau_m[idx]):4.1f} ms, ORNs at {hz:4.1f} Hz: leak "
              f"{np.median(leak[idx]):6.1f} mV, {np.median(dv[idx]):5.1f} mV of resting "
              "drive")  # fmt: skip
    dm1 = float(np.median(leak[c.select(["DM1_lPN"])]))
    inside = abs(dm1 - NO_INPUT_REST_MV) <= NO_INPUT_SPREAD_MV
    print(f"  DM1's leak {dm1:.1f} against the no-input rest {NO_INPUT_REST_MV:.0f} +- "
          f"{NO_INPUT_SPREAD_MV:.0f} (withheld check 1): "
          f"{'inside' if inside else 'outside'}")  # fmt: skip


def transform(c: connectome.Connectome, p: lif.Params, seeds: int = SEEDS) -> pd.DataFrame:
    """Each glomerulus's ORNs at TRANSFORM_HZ, the PNs' peak PEAK_MS rate, seed mean."""
    # The recording's axes: the ORN rate is the forced rate (lif.forced cuts the spontaneous
    # background under it) and the PN's peak keeps its rest inside, as Fig 6a plots both.
    sub, _, _ = antennal_lobe(c)
    model_identity.print_identity(sub, p)
    plan, jobs = [], []
    for g in TRANSFORM_GLOMERULI:
        orn, pn = sub.select([f"ORN_{g}"]), sub.select([f"{g}_adPN", f"{g}_lPN"])
        for hz in TRANSFORM_HZ:
            for seed in range(seeds):
                plan.append((g, hz, seed, pn))
                stim = [Stimulus(orn, hz, T0_MS, T0_MS + TRANSFORM_MS)] if hz else []
                jobs.append(lif.Job(sub, p, T0_MS + TRANSFORM_MS + 100, stim, seed))
    # One glomerulus per launch: an ignited lobe fires a million spikes in a run, so each run
    # needs the full record cap, which a launch of 168 would divide eightfold.
    got = parallel.run_many(jobs, batch=len(TRANSFORM_HZ) * seeds)
    rows = []
    for (g, hz, seed, pn), s in zip(plan, got, strict=True):
        peaks = [
            s.rate(pn, t, t + PEAK_MS)
            for t in np.arange(T0_MS, T0_MS + TRANSFORM_MS - PEAK_MS + 1, 10)
        ]
        end = T0_MS + TRANSFORM_MS  # the sustained read: the stimulus's last PEAK_MS
        rows.append((g, hz, seed, max(peaks), s.rate(pn, end - PEAK_MS, end), s.censored))
    columns = ["glomerulus", "orn_hz", "seed", "pn_hz", "late_hz", "censored"]
    df = pd.DataFrame(rows, columns=columns)
    return df.groupby(["glomerulus", "orn_hz"], as_index=False).agg(
        pn_hz=("pn_hz", "mean"), late_hz=("late_hz", "mean"), censored=("censored", "any")
    )


def score_transform(pred: pd.DataFrame) -> tuple[float, float, float, bool]:
    """The prediction against the digitized curves: r, RMS Hz, the digitized range, bars met."""
    obs = pd.read_parquet(TRANSFORM_TARGETS).query("kind == 'curve'")
    both = obs.merge(pred, on=["glomerulus", "orn_hz"], suffixes=("_obs", "_pred"))
    varies = both.pn_hz_pred.std() > 0  # a constant prediction has no correlation
    r = float(np.corrcoef(both.pn_hz_obs, both.pn_hz_pred)[0, 1]) if varies else 0.0
    rms = float(np.sqrt(((both.pn_hz_obs - both.pn_hz_pred) ** 2).mean()))
    span = float(both.pn_hz_obs.max() - both.pn_hz_obs.min())
    return r, rms, span, r > TRANSFORM_R and rms < TRANSFORM_RMS * span


def print_transform(pred: pd.DataFrame) -> None:
    wide = pred.pivot_table(index="glomerulus", columns="orn_hz", values="pn_hz")
    print(f"\n  PN peak {PEAK_MS:.0f} ms rate, Hz, the rest inside it, against the forced ORN rate "
          f"(Bhandawat 2007 Fig 6a's axes), seed mean:")  # fmt: skip
    print("  " + wide.round(1).to_string().replace("\n", "\n  "))
    if pred.censored.any():
        print(
            "  censored: "
            + ", ".join(
                f"{r.glomerulus} at {r.orn_hz:.0f} Hz" for r in pred[pred.censored].itertuples()
            )
        )
    if Path(TRANSFORM_TARGETS).exists():
        r, rms, span, ok = score_transform(pred)
        print(f"  against Bhandawat 2007 Fig 6a over {len(TRANSFORM_GLOMERULI) * 7} points inside"
              f" the axes: r {r:.2f}, bar {TRANSFORM_R}; RMS {rms:.1f} Hz, bar {TRANSFORM_RMS:.2f}"
              f" x the digitized range {span:.0f}: {'passes' if ok else 'fails'}")  # fmt: skip


# 9c. The full graph: the static read over the grid, then the threshold-distance controller
# d_i, one multiplicative step per iteration toward its family's target, to a frozen fixed point.
TAG = "9c"  # the tag `Params.operating` names; the cache is per tag, wiring key and gain
# The recorded rest rates: PN 4.6 and KC 0.1 (Turner 2008), LN 3.45 (Wilson and Laurent 2005 with
# Nagel and Wilson 2016), ring 5 (Okubo 2020), DN 0 (Ache 2019 Nat Neurosci); no other family.
TARGET_HZ = {"ALPN": 4.6, "ALLN": LN_REST_HZ, "KC": 0.1, "ring": 5.0, "DN": 0.0}
# Motor neurons sit with the DNs, their muscles still at rest (Gordon and Scott 2009's MN9 fires
# with the extension); MBON-a3 and WL-L are withheld.
OUTPUT = ["descending_neuron", "cb_motor", "vnc_motor"]  # superclasses at TARGET_HZ["DN"]
ETA = 0.5  # the step: d_i <- d_i ((r_i + FLOOR_HZ) / (target_i + FLOOR_HZ)) ** ETA
FLOOR_HZ = 0.2  # the rate a silent cell and a silent target are read at, so a step is finite
BOUNDS_MV = (2.0, 80.0)  # d_i's range
TOLERANCE = 0.03  # the largest |log step| under which the iteration has converged
MAX_ITER = 25
CYCLE = 4  # iterations alternating between an ignited read and none: an alternation
SUGAR_HZ = (100.0, 20.0)
ODOUR_MS = (200.0, 700.0)
APL_NS = 4.0  # effective APL light conductance, also Fig 5C's drug-comparison level
PERTURB_ITER = 6  # iterations under the perturbation, then as many released


def targets(c: connectome.Connectome) -> np.ndarray:
    """Per neuron, the target rest rate in Hz, nan for every family without a recording."""
    n = c.neurons
    out = np.full(c.n, np.nan)
    out[(n["class"] == "ALPN").to_numpy()] = TARGET_HZ["ALPN"]
    out[(n["class"] == "ALLN").to_numpy()] = TARGET_HZ["ALLN"]
    out[(n["class"] == "Kenyon_Cell").to_numpy()] = TARGET_HZ["KC"]
    out[n.type.fillna("").str.match(r"^ER\d").to_numpy()] = TARGET_HZ["ring"]
    out[n.superclass.isin(OUTPUT).to_numpy()] = TARGET_HZ["DN"]
    return out


def odour(c: connectome.Connectome) -> Stimulus:
    """Ethyl butyrate: each mapped ORN type at its Hallem and Carlson 2006 response for ODOUR_MS,
    with non-synaptic sensillar ephaptic coupling (Su 2012) when enabled in model.MECHANISMS."""
    from learn2fly import model as _model  # noqa: PLC0415

    table = pd.read_parquet(ODOUR_TARGETS).groupby("type").response_hz.max().clip(lower=0)
    rates = {name.removeprefix("ORN_"): float(hz) for name, hz in table.items()}
    if _model.MECHANISMS["ephaptic coupling"].on and getattr(_model, "EPHAPTIC_STRENGTH", 0.0) > 0:
        from learn2fly.core import physiology  # noqa: PLC0415

        rates = physiology.ephaptic_rates(rates, strength=float(_model.EPHAPTIC_STRENGTH))
    idx, scale = [], []
    for name, hz in table.items():
        cells = c.select([name])
        idx.append(cells)
        scale.append(np.full(cells.size, rates.get(name.removeprefix("ORN_"), float(hz))))
    return Stimulus(np.concatenate(idx), 1.0, ODOUR_MS[0], ODOUR_MS[1], np.concatenate(scale))


def mixture(c: connectome.Connectome, p: lif.Params, seed: int) -> list[tuple[lif.Job, list]]:
    """The controller's trials with unstimulated windows: rest, sugar at SUGAR_HZ, the odour."""
    from learn2fly.validation import reflexes  # noqa: PLC0415 - the gate owns the sugar cells

    # No loom, no bitter (CLAUDE.md "Model welfare").

    sugar = c.select(reflexes.SUGAR)
    trials = [(lif.Job(c, p, REST_MS, [], seed), [(0.0, REST_MS)])]
    for hz in SUGAR_HZ:
        job = lif.Job(c, p, 1000.0, [Stimulus(sugar, hz, 200.0, 800.0)], seed)
        trials.append((job, [(0.0, 200.0), (800.0, 1000.0)]))
    job = lif.Job(c, p, 1000.0, [odour(c)], seed)
    trials.append((job, [(0.0, ODOUR_MS[0]), (ODOUR_MS[1], 1000.0)]))
    return trials


def rates(
    c: connectome.Connectome, p: lif.Params, seeds: int, extra: list[Stimulus] = ()
) -> tuple[np.ndarray, int]:
    """Per neuron, Hz over the mixture's unstimulated windows, `extra` added; the censored count."""
    # A censored trial's windows end at its censor time, a flag; no record left reads nan.
    trials = [t for seed in range(seeds) for t in mixture(c, p, seed)]
    jobs = [lif.Job(job.c, job.p, job.duration_ms, [*job.stimuli, *extra], job.seed)
            for job, _ in trials]  # fmt: skip
    got = parallel.run_many(jobs)
    total = np.zeros(c.n)
    seconds = 0.0
    censored = 0
    for (_, windows), s in zip(trials, got, strict=True):
        end = float(s.t_ms.max()) if s.censored and s.t_ms.size else np.inf
        censored += s.censored
        for t0, t1 in windows:
            if (t1 := min(t1, end)) > t0:
                seconds += (t1 - t0) / 1000
                total += np.bincount(s.neuron[(s.t_ms >= t0) & (s.t_ms < t1)], minlength=c.n)
    return total / seconds if seconds else np.full(c.n, np.nan), censored


def distances(c: connectome.Connectome, p: lif.Params) -> np.ndarray:
    """The threshold distance the static read gives every neuron, the controller's start."""
    _, v_th, rest, _ = lif.operating_point(c, replace(p, operating=None))
    return v_th - rest


def held(c: connectome.Connectome) -> np.ndarray:
    """The cells the controller never moves: no recorded target, a terminal or a graded cell."""
    return np.isnan(targets(c)) | lif.terminals(c) | (lif.by_family(c, lif.GRADED, 0.0) > 0)


def step(d: np.ndarray, r: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The unclipped multiplicative step toward the target; nan where the target is nan."""
    return d * ((r + FLOOR_HZ) / (target + FLOOR_HZ)) ** ETA


def advance(d: np.ndarray, r: np.ndarray, goal: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """One controller step: the moved cells clipped to BOUNDS_MV, the fixed ones as they were."""
    return np.where(fixed, d, np.clip(step(d, r, goal), *BOUNDS_MV))


def iterate(  # noqa: PLR0913 - the start, the budget and the tag are the controller's knobs
    c: connectome.Connectome, p: lif.Params, seeds: int, d: np.ndarray | None = None,
    iterations: int = MAX_ITER, tag: str = "iterating",
) -> tuple[np.ndarray, pd.DataFrame, str]:  # fmt: skip
    """The controller from `d`.

    Returns:
        The landed d_i, a row per iteration, and the outcome: `converged` (the largest unclipped
        step of a moved cell under TOLERANCE, none on a bound), `bound` (the interior at
        tolerance while pinned cells miss their target, infeasibility within the bounds),
        `alternation` (CYCLE iterations alternating between an ignited read and none),
        `ignited` (no record to step from) or `budget`.
    """
    d = distances(c, p) if d is None else d.copy()
    goal, fixed, fam = targets(c), held(c), families(c)
    p = replace(p, operating=tag)
    rows, outcome = [], "budget"
    for k in range(iterations):
        lif.OPERATING[lif.operating_name(c, p)] = d
        model_identity.print_identity(c, p)
        r, censored = rates(c, p, seeds)
        rows.append({"iteration": k, "censored": censored,
                     **{name: float(r[idx].mean()) for name, idx in fam.items()}})  # fmt: skip
        if np.isnan(r).all():
            outcome = "ignited"
            rows[-1]["largest_step"] = np.nan
            print(f"  iteration {k:2d}: every trial censored before its windows, no read",
                  flush=True)  # fmt: skip
            break
        want = step(d, r, goal)  # the unclipped ask
        moved = ~fixed
        on_bound = moved & ((d <= BOUNDS_MV[0]) | (d >= BOUNDS_MV[1]))
        error = np.abs(np.log(want / d))
        interior = float(error[moved & ~on_bound].max()) if (moved & ~on_bound).any() else 0.0
        pinned = int((on_bound & (error > TOLERANCE)).sum())
        rows[-1]["largest_step"] = interior
        print(
            f"  iteration {k:2d}: largest interior step {interior:.3f}, {pinned} at a bound, "
            f"censored {censored}, "
            + ", ".join(
                f"{name} {r[idx].mean():.2f} ({(r[idx] == 0).mean():.0%} silent)"
                for name, idx in fam.items()
            ),
            flush=True,
        )
        d = advance(d, r, goal, fixed)
        if interior < TOLERANCE:
            outcome = "converged" if pinned == 0 else "bound"
            break
        last = [row["censored"] > 0 for row in rows[-CYCLE:]]
        if len(last) == CYCLE and last[::2] != last[1::2] and len(set(last[::2])) == 1:
            outcome = "alternation"
            break
    print(f"  outcome: {outcome} after {len(rows)} iterations", flush=True)
    lif.OPERATING[lif.operating_name(c, p)] = d
    model_identity.print_identity(c, p)
    return d, pd.DataFrame(rows), outcome


def families(c: connectome.Connectome) -> dict[str, np.ndarray]:
    """The families the controller reports: the targets' and the two withheld ones."""
    n = c.neurons
    return {
        "PN": np.flatnonzero((n["class"] == "ALPN").to_numpy()),
        "LN": np.flatnonzero((n["class"] == "ALLN").to_numpy()),
        "KC": np.flatnonzero((n["class"] == "Kenyon_Cell").to_numpy()),
        "ring": np.flatnonzero(n.type.fillna("").str.match(r"^ER\d").to_numpy()),
        "DN": np.flatnonzero(n.superclass.isin(OUTPUT).to_numpy()),
        "MBON-a3": c.select(["MBON14"]),
        "WL-L": c.select(["LAL138"]),
    }


def cache_path(c: connectome.Connectome, p: lif.Params) -> Path:
    return Path(lif.OPERATING_DIR) / f"{lif.operating_name(c, replace(p, operating=TAG))}.npy"


def fixed_point(c: connectome.Connectome, p: lif.Params, seeds: int = 6) -> np.ndarray:
    """The landed distances for this wiring and gain, cached; a run without convergence raises."""
    path = cache_path(c, p)
    if path.exists():
        d = np.load(path)
    else:
        d, history, outcome = iterate(c, p, seeds)
        if outcome != "converged":  # the landed distances stay beside the cache, for a resume
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path.with_name(f"{path.stem}-{outcome}-eta{ETA:g}.npy"), d)
            msg = f"no fixed point at gain {p.gain:.4f}: {outcome} after {len(history)} iterations"
            raise ValueError(msg)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, d)
    lif.OPERATING[lif.operating_name(c, replace(p, operating=TAG))] = d
    model_identity.print_identity(c, replace(p, operating=TAG))
    return d


WITHHELD_HZ = {"MBON-a3": 12.0, "WL-L": 31.0}  # Hafez 2023, Turner-Evans 2017: never targets


def regulated_null(
    c: connectome.Connectome, name: str, p: lif.Params, seeds: int
) -> connectome.Connectome:
    """`reflexes.NULLS[name]` rewired with seed 0, regulated to its own fixed point, cached."""
    from learn2fly.validation import reflexes  # noqa: PLC0415 - the gate owns the nulls

    within = reflexes.NULLS[name]
    null = c.rewired(0, within=None if within is None else c.neurons[within])
    print(f"\n{name} null, wiring {null.key}: its own fixed point", flush=True)
    fixed_point(null, p, seeds)
    return null


def print_grid(c: connectome.Connectome, seeds: int) -> None:
    """9d's reduced fit: the controller at every grid gain, each fixed point through the gate."""
    from learn2fly.validation import reflexes  # noqa: PLC0415 - the gate owns the checks

    phys = GRID_GAIN
    scores = {}
    for f in GRID:
        p = lif.Params(gain=f * phys)
        print(f"\ngain {p.gain:.4f}, {f} of the physiological", flush=True)
        try:
            print_fixed_point(c, p, seeds)
        except ValueError as e:
            print(f"  {e}")
            continue
        p = replace(p, operating=TAG)
        ms = []
        for seed in range(3):
            try:
                ms.append(reflexes.measure(c, p, seed))
            except OverflowError:
                print(f"  seed {seed}: a gate trial censored")
        if ms:
            reflexes.print_table(f"gate at gain {p.gain:.4f}", [reflexes.checks(m) for m in ms])
            reflexes.print_measured(ms)
            scores[p.gain] = float(np.mean([reflexes.objective(m) for m in ms]))
            print(f"  objective {scores[p.gain]:.3f} over {len(ms)} seeds", flush=True)
    if scores:
        best = min(scores, key=scores.get)
        print(f"\nbest objective {scores[best]:.3f} at gain {best:.4f}: the candidate for PARAMS")


def print_fixed_point(c: connectome.Connectome, p: lif.Params, seeds: int) -> None:
    """The fixed point, then per family target, rate, landed and static distance, withheld rows."""
    d = fixed_point(c, p, seeds)
    static = distances(c, p)
    goal = targets(c)
    r, censored = rates(c, replace(p, operating=TAG), seeds)
    print(f"\nfixed point at gain {p.gain:.4f}, {seeds} seeds, {censored} censored trials: rates"
          " over the mixture's unstimulated windows, distances the median")  # fmt: skip
    print(f"  {'family':>8s}{'n':>7s}{'target':>8s}{'Hz':>8s}{'d mV':>8s}{'static':>8s}  note")
    for name, idx in families(c).items():
        note = f"withheld, fly {WITHHELD_HZ[name]:.0f} Hz" if name in WITHHELD_HZ else ""
        print(f"  {name:>8s}{idx.size:7d}{goal[idx].mean():8.2f}{r[idx].mean():8.2f}"
              f"{np.median(d[idx]):8.2f}{np.median(static[idx]):8.2f}  {note}")  # fmt: skip
    moved = np.flatnonzero(~held(c))
    print(f"  regulated cells: {moved.size:,}, {r[moved].mean():.2f} Hz, d median "
          f"{np.median(d[moved]):.2f} mV, {(d[moved] <= BOUNDS_MV[0]).mean():.1%} at the lower "
          f"bound, {(d[moved] >= BOUNDS_MV[1]).mean():.1%} at the upper; the other "
          f"{c.n - moved.size:,} hold their static distance")  # fmt: skip


def perturb(c: connectome.Connectome, p: lif.Params, seeds: int) -> pd.DataFrame:
    """From the fixed point: APL over-activated then released, and silenced; KC Hz per iteration."""
    d0 = fixed_point(c, p, seeds)
    apl = c.select(["APL"])
    rows = []
    over = replace(p, operating="perturb")
    forced = [Stimulus(apl, 0.0, 0.0, 1000.0, conductance_ns=APL_NS)]
    goal, fixed, kc = targets(c), held(c), families(c)["KC"]

    def run(graph: connectome.Connectome, d: np.ndarray, label: str, extra: list) -> np.ndarray:
        for k in range(PERTURB_ITER):
            lif.OPERATING[lif.operating_name(graph, over)] = d
            model_identity.print_identity(graph, over)
            r, censored = rates(graph, over, seeds, extra)
            rows.append((label, k, float(r[kc].mean()), float(d[kc].mean()), censored))
            print(f"  {label} {k}: KC {r[kc].mean():.3f} Hz, d {d[kc].mean():.2f} mV, censored "
                  f"{censored}", flush=True)  # fmt: skip
            d = advance(d, r, goal, fixed)
        return d

    d = run(c, d0, "APL over-activated", forced)
    run(c, d, "released", [])
    run(c.silenced(apl), d0, "APL silenced", [])
    return pd.DataFrame(rows, columns=["arm", "iteration", "kc_hz", "kc_d_mv", "censored"])


def print_static(
    c: connectome.Connectome, seeds: int, fractions: dict[float, str] | None = None
) -> None:
    """The gate's rest and sugar trials over the grid at the static read: the window decision."""
    from learn2fly.validation import reflexes  # noqa: PLC0415 - the gate owns the trials

    phys = GRID_GAIN
    fam = families(c)
    mn9 = c.select(reflexes.MN9)
    unforced = np.flatnonzero(~lif.terminals(c))
    fractions = fractions or dict.fromkeys(GRID, "")
    print(f"\nstatic read on the full graph, gains {[f'{f:g}' for f in fractions]} x the "
          f"physiological {phys:.4f}, {seeds} seeds: rest, sugar 100 Hz and quiet trials; a "
          f"censored trial is left out of every mean")  # fmt: skip
    print(f"  {'gain':>8s}{'net Hz':>8s}{'PN':>7s}{'LN':>7s}{'KC':>7s}{'ring':>7s}{'DN':>7s}"
          f"{'MN9 sugar':>11s}{'return':>8s}{'censored':>9s}")  # fmt: skip
    for f, label in fractions.items():
        p = lif.Params(gain=f * phys)
        model_identity.print_identity(c, p)
        jobs = [
            t for seed in range(seeds) for t in (reflexes.trials(c, p, seed)[k] for k in (0, 1, 6))
        ]
        got = parallel.run_many(jobs)
        rest, sugar, quiet = ([s for s in got[k::3] if not s.censored] for k in range(3))
        cen = sum(s.censored for s in got)
        mean = lambda values: float(np.mean(values)) if values else np.nan  # noqa: E731 - a local alias
        hz = {name: mean([s.rate(idx, 0, REST_MS) for s in rest]) for name, idx in fam.items()}
        net = mean([s.rate(unforced, 0, REST_MS) for s in rest])
        mn9_hz = mean([s.rate(mn9, 250, 800) for s in sugar])
        back = mean([s.rate(unforced, 1700, 2000) for s in quiet]) - net
        print(f"  {p.gain:8.4f}{net:8.3f}{hz['PN']:7.2f}{hz['LN']:7.2f}{hz['KC']:7.2f}"
              f"{hz['ring']:7.2f}{hz['DN']:7.2f}{mn9_hz:11.2f}{back:8.3f}{cen:9d}  {label}",
              flush=True)  # fmt: skip


def main(  # noqa: PLR0913 - one flag per experiment
    seeds: int,
    mechanism: list[str] | None,
    static: bool,  # noqa: FBT001 - a flag
    controller: bool,  # noqa: FBT001 - a flag
    perturbation: bool,  # noqa: FBT001 - a flag
    nulls: bool,  # noqa: FBT001 - a flag
    grid: bool,  # noqa: FBT001 - a flag
    fractions: list[float],
    pins: bool = False,  # noqa: FBT001, FBT002 - a flag
    synapse: str = DEFAULT_SETTING,
    tau_m: float | None = None,
) -> int:
    """Nonzero unless the ORN synapse's pins match their derivation (`print_pins`)."""
    t0 = time.perf_counter()
    c = connectome.load()
    with setting(c, synapse, tau_m):
        model_identity.print_identity(c, lif.Params(gain=lif.NETWORK_GAIN))
        print(f"ORN synapse setting {synapse}, the PN's tau_m "
              f"{lif.FAMILIES[('class', 'ALPN')][3]} ms")  # fmt: skip
        ok = print_pins(c)
        if pins:
            return 0 if ok else 1
        return experiments(c, seeds, mechanism, static, controller, perturbation, nulls, grid,
                           fractions, t0) or int(not ok)  # fmt: skip


def experiments(  # noqa: PLR0913, C901 - one flag per experiment
    c: connectome.Connectome,
    seeds: int,
    mechanism: list[str] | None,
    static: bool,  # noqa: FBT001 - a flag
    controller: bool,  # noqa: FBT001 - a flag
    perturbation: bool,  # noqa: FBT001 - a flag
    nulls: bool,  # noqa: FBT001 - a flag
    grid: bool,  # noqa: FBT001 - a flag
    fractions: list[float],
    t0: float,
) -> int:
    if not (mechanism or static or controller or perturbation or nulls or grid):
        print_local(c, seeds)
    phys = GRID_GAIN
    for name in mechanism or ():
        for f in fractions:
            print(f"\nBhandawat transform under {name} at {f:g} of the grid's gain, "
                  f"{f * phys:.4f}")  # fmt: skip
            with routes(lif.ROUTES | MECHANISMS[name]):
                print_transform(transform(c, lif.Params(gain=f * phys), seeds))
    if static:
        labels = dict.fromkeys(GRID, "") | dict.fromkeys(EXPLORATORY, "exploratory")
        print_static(c, seeds, dict(sorted(labels.items())))
    for f in fractions if (controller or perturbation or nulls) else ():
        p = lif.Params(gain=f * phys)
        if controller:
            print_fixed_point(c, p, seeds)
        if perturbation:
            print(perturb(c, p, seeds).round(3).to_string(index=False))
        if nulls:
            from learn2fly.validation import reflexes  # noqa: PLC0415 - the gate owns the nulls

            for name in reflexes.NULLS:
                regulated_null(c, name, p, seeds)
    if grid:
        print_grid(c, seeds)
    print(f"\n{time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--pins", action="store_true", help="the ORN synapse's pins alone")
    ap.add_argument("--setting", choices=list(lif.ORN_SYNAPSE), default=DEFAULT_SETTING,
                    help="the ORN synapse's slow component: A measured, B refit")  # fmt: skip
    ap.add_argument("--tau-m", type=float, help="the PN's membrane constant, Nagel's 5 ms")
    ap.add_argument(
        "--transform",
        choices=list(MECHANISMS),
        action="append",
        help="the Bhandawat prediction under this mechanism; repeatable",
    )
    ap.add_argument(
        "--fraction", type=float, action="append",
        help="a fraction of the physiological gain for --transform, --controller, --perturb "
             "and --nulls; repeatable, default 1",
    )  # fmt: skip
    ap.add_argument("--static", action="store_true", help="9c's static read over the grid")
    ap.add_argument(
        "--controller", action="store_true", help="run the controller to its fixed point"
    )
    ap.add_argument(
        "--perturb", action="store_true", help="the APL perturbation from the fixed point"
    )
    ap.add_argument(
        "--nulls",
        action="store_true",
        help="each of reflexes.NULLS regulated to its own fixed point",
    )
    ap.add_argument(
        "--grid",
        action="store_true",
        help="the controller at every grid gain, each fixed point through the gate",
    )
    ap.add_argument("--eta", type=float, default=ETA, help="the step exponent, 9d's dial")
    a = ap.parse_args()
    ETA = a.eta
    sys.exit(main(a.seeds, a.transform, a.static, a.controller, a.perturb, a.nulls, a.grid,
                  a.fraction or [0.5], pins=a.pins, synapse=a.setting, tau_m=a.tau_m))  # fmt: skip
