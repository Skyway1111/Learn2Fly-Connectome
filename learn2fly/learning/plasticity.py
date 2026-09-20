"""Bounded strengths per KC-to-MBON pair and compartment from KC and DAN spike times."""

# The rule and its sources: research/learning/bounded-rule.md.

# file-length-ok: the compartment map, the numba event loop and the state it advances are one

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple

import numba
import numpy as np
import pandas as pd
from numba import njit, prange

from learn2fly.build import build_mb_synapses
from learn2fly.core import model_identity
from learn2fly.learning import conditioning

if TYPE_CHECKING:
    from collections.abc import Sequence

    from learn2fly.core import connectome, lif

COMPARTMENTS = build_mb_synapses.COMPARTMENTS
ARMS = ("wt", "dopr1", "dopr2", "gq")  # each receptor arm deletes its branch and nothing else
DOSES = ("uniform", "anatomical")
# Time constants from step 2 and step 4's candidate b (docs/plans/2026-09-15-tonic-phasic.md);
# the bounded gains from data/learning-fit-step4.log.
W_MAX = 8.0  # declared ceiling, checked against the fitted backward point's floor
W_START = 1.0  # every strength's start, a declared parameter of the gains (transduction-audit.md)
RULE = {
    "w_max": W_MAX,
    "tau_k": 1000.0,  # the KC calcium trace's decay: the step 3 scan's candidate, Fig 5E 0.23
    "tau_d": 1899.03,  # the sensor's decay, Fig 5C: the train's e-fold that pins vmax
    "tau_i": 500.0,  # the two-stage IP3 cascade's one constant: the Fig 5E shapes
    "eta_a": 5.51015e-05,  # depression per ms of coincidence, Fig 6E forward on g4 contacts
    "eta_e": 0.0403542,  # potentiation per IP3 unit, Fig 6E backward on g4 contacts
    "tau_a": 2576.75,  # cAMP's decay, an observable: Fig 5D's 0 s trace
    "tau_e": 6425.63,  # ER calcium's return, an observable: Fig 5D's -1.2 s trace
    "beta": 5.12516,  # the DAN-alone cAMP drive, an observable: Fig 5E's level at 6 s
    # Step 4's transduction, off at zero (tonic-writing.md): candidate b, the low-level
    # constant km / vmax 100 ms and vmax from Handler's train e-fold (learning.clearance).
    "km": 0.152084,  # saturable clearance dD/dt = -vmax D / (km + D), pulse units per ms
    "vmax": 0.00152084,
    "n_hill": 0.0,  # the cooperative read a(D) = D^n / (K^n + D^n) on every branch; 0 reads D
    "k_hill": 0.0,
}
TRANSDUCTION = ("km", "vmax", "n_hill", "k_hill")
# Step 5's mAChR-B gate, a setting a caller hands `Rule.new` and never a `RULE` key, so a gated
# arm carries its own hash (docs/plans/2026-09-16-interference.md). `gate_a` 0 is the absent arm.
GATE = ("gate_a", "gate_k", "gate_n")
T_START = -1e9  # ms, every trace's stamp before its first event: finite, so no inf arithmetic
MAJORITY = 0.5  # a DAN sits on the right when this share of its KC targets' somas do
FLUSH = 1e-10  # pulse units: below this a dopamine trace on the transduction path is spent
# Between sweeps a pair without events keeps its stamp, so its factor reaches the kernel at
# most this late; a run's last launch always sweeps (numerical-findings.md).
SWEEP_MS = 50.0
# Gauss-Legendre on [-1, 1] for the transduction path: five nodes on a sub-interval over half
# the width h, three over a sixteenth, two under it (a 2 ms launch's sweep), each inside 1e-9.
GL_N = (5, 3, 2)
GL_X = np.array([
    [-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640],
    [-0.7745966692414834, 0.0, 0.7745966692414834, 0.0, 0.0],
    [-0.5773502691896257, 0.5773502691896257, 0.0, 0.0, 0.0],
])  # fmt: skip
GL_W = np.array([
    [0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665,
     0.2369268850561891],
    [0.5555555555555556, 0.8888888888888888, 0.5555555555555556, 0.0, 0.0],
    [1.0, 1.0, 0.0, 0.0, 0.0],
])  # fmt: skip
NEWTON = 60  # iterations at most for the saturable decay's implicit solve


def partitions(replicates: int) -> int:
    """Row blocks per replicate, so the rule's `prange` divides evenly over the machine."""
    # A pair's state is its own, so rows split across threads without changing any arithmetic.
    # `prange` is static, so take the fewest blocks within 5% of the best jobs-per-thread ratio.
    threads = numba.get_num_threads()
    wall = [-(-replicates * p // threads) / p for p in range(1, threads + 1)]
    return next(p for p, w in enumerate(wall, 1) if w <= 1.05 * min(wall))


def row_bounds(rows: int, parts: int) -> np.ndarray:
    return np.linspace(0, rows, parts + 1).astype(np.int64)


# The rule state a backend advances, in the order `gpu.prepare_rule` uploads it. The first
# nine are (B, N, C), then the KC trace and its stamp (B, N), then the strengths (B, E, C).
DEVICE_STATE = ("dop", "g", "ip3", "camp", "er", "alpha", "beta", "ts", "coin", "k", "tk", "w")
M2_STATE = ("prot", "tag", "latent")  # the causal rule's (B, N, C) after them, empty here
NO_M2 = dict.fromkeys(M2_STATE, np.empty(0))


class DeviceView(NamedTuple):
    """One `Rule` as a backend sees it: the arrays it advances, the maps, and the constants."""

    state: dict  # DEVICE_STATE then M2_STATE name -> the rule's own array, written back in place
    consts: np.ndarray  # (13,), or the causal rule's (C, 28) by column
    rule_row: np.ndarray  # neuron -> its row in the kernel's `fired`, KC rows then DAN rows
    dose_ptr: np.ndarray  # per KC row, its doses in ascending DAN row, the record's order
    dose_dan: np.ndarray
    dose_col: np.ndarray
    dose_amt: np.ndarray
    edge_ptr: np.ndarray  # per KC row, its plastic edges
    edge_of: np.ndarray
    share: np.ndarray
    rows: int  # `fired` rows: the KC rows and the DAN rows
    camp_on: bool
    ip3_on: bool
    collocation: np.ndarray  # the causal rule's `causal.COLLOCATION`, empty here
    first: np.ndarray  # (N, C) int32 its pairs' first labelled edge or -1, empty here
    groups: tuple  # `dose_groups`, or five empty arrays where the rule is not factored
    live: np.ndarray  # (B,) bool, the replicates the rule writes; a frozen twin is False
    normalizer: float = 1.0  # fixed operating strength, not learned state


class Compartments(NamedTuple):
    """The plastic edges' compartment shares and every tiling DAN's dose onto the KC rows."""

    edges: np.ndarray  # (E,) graph edge index, the rule's plastic set
    kc_row: np.ndarray  # (E,) the edge's KC row
    kcs: np.ndarray  # (N,) KC neuron index per row
    share: np.ndarray  # (E, C) the edge's synapse share in each COMPARTMENTS entry
    dans: np.ndarray  # (J,) DAN neuron index per row
    ptr: np.ndarray  # (J + 1,) CSR over target, label and dose
    target: np.ndarray  # KC row per dose
    label: np.ndarray  # compartment column per dose
    dose: np.ndarray  # the D increment per DAN spike
    kc_of: np.ndarray  # neuron -> KC row or -1
    dan_of: np.ndarray  # neuron -> DAN row or -1


def compartments(
    c: connectome.Connectome, circ: conditioning.Circuit, dose: str = "uniform", spikes: int = 1
) -> Compartments:
    """From the synapse file: shares per edge, and per DAN cell its compartments, side and dose."""
    # A DAN doses the compartments its type tiles on its KC targets' majority soma side; both
    # doses put one unit per full pulse of `spikes` on the compartment's KCs (timing-rule.md).
    sub, table = circ.sub, circ.plastic
    kcs, kc_row = np.unique(table.pre.to_numpy(), return_inverse=True)
    share = table[list(COMPARTMENTS)].to_numpy(float) / table.synapses.to_numpy()[:, None]
    kc_of = np.full(sub.n, -1, np.int32)
    kc_of[kcs] = np.arange(kcs.size, dtype=np.int32)
    has = np.zeros((kcs.size, len(COMPARTMENTS)), bool)  # KC row has a plastic synapse in c
    np.logical_or.at(has, kc_row, share > 0)
    tiles: dict[str, set[str]] = {}
    for by_type in build_mb_synapses.COMPARTMENT_DANS.values():
        for t, label in by_type.items():
            tiles.setdefault(t, set()).add(label)
    types, side = sub.neurons.type.to_numpy(), sub.neurons.somaSide.to_numpy()
    syn = conditioning.mb_synapses(c, sub, ["compartment"])
    pre, post = syn.pre.to_numpy(), syn.post.to_numpy()
    keep = (pre >= 0) & (post >= 0)
    keep &= pd.Series(types[np.maximum(pre, 0)]).isin(list(tiles)).to_numpy()
    keep &= kc_of[np.maximum(post, 0)] >= 0
    rows = pd.DataFrame(
        {
            "dan": pre[keep],
            "kc": kc_of[post[keep]],
            "col": pd.Index(COMPARTMENTS).get_indexer(syn.compartment[keep]),
        }
    )
    rows = rows[rows.col >= 0]
    own = [COMPARTMENTS[q] in tiles[types[j]] for j, q in zip(rows.dan, rows.col, strict=True)]
    rows = rows[np.array(own, bool)]
    dans = np.unique(rows.dan.to_numpy())
    dan_of = np.full(sub.n, -1, np.int32)
    dan_of[dans] = np.arange(dans.size, dtype=np.int32)
    on_right = pd.Series((side[kcs[rows.kc]] == "R").astype(float), index=rows.dan.to_numpy())
    dan_side = np.where(on_right.groupby(level=0).mean().loc[dans] > MAJORITY, "R", "L")
    kc_side = side[kcs]
    counts = rows.groupby(["dan", "col", "kc"]).size()
    tiling = counts.groupby(["dan", "col"]).size().reset_index()[["dan", "col"]]
    tiling["side"] = dan_side[dan_of[tiling.dan]]
    cells = tiling.groupby(["col", "side"]).size()  # N per compartment and side
    ptr, target, label, amount = [0], [], [], []
    totals: dict[tuple[int, str], float] = {}  # (compartment, side) -> its cells' synapses
    for j, s in zip(dans, dan_side, strict=True):
        for q in tiling.col[tiling.dan == j]:
            targets = np.flatnonzero(has[:, q] & (kc_side == s))
            if dose == "uniform":
                per = np.full(targets.size, 1.0 / cells[(q, s)])
            else:  # the cell's synapses per target KC, a full pulse's mean over the targets 1
                if (q, s) not in totals:
                    own = tiling.dan[(tiling.col == q) & (tiling.side == s)]
                    totals[(q, s)] = sum(counts.loc[(int(d), q)].reindex(targets).fillna(0).sum()
                                         for d in own)  # fmt: skip
                onto = counts.loc[(j, q)].reindex(targets).dropna()
                per = onto.to_numpy(float) * targets.size / totals[(q, s)]
                targets = onto.index.to_numpy()
            target.append(targets)
            label.append(np.full(targets.size, q))
            amount.append(per)
        ptr.append(sum(t.size for t in target))
    return Compartments(
        table.edge.to_numpy(),
        kc_row.astype(np.int64),
        kcs,
        share,
        dans,
        np.array(ptr, np.int64),
        np.concatenate(target).astype(np.int64),
        np.concatenate(label).astype(np.int64),
        np.concatenate(amount) / spikes,
        kc_of,
        dan_of,
    )


@njit(cache=True)
def _touch(i, c, touched, hits, n_hits) -> None:  # noqa: ANN001 - numba takes flat arrays
    """Mark (i, c) moved and record it once, so `apply` reads a list, not a dense scan."""
    if not touched[i, c]:
        touched[i, c] = True
        hits[n_hits[0]] = i * touched.shape[1] + c
        n_hits[0] += 1


@njit(cache=True)
def _gate(k: float, a: float, k_half: float, n: float) -> float:
    """mAChR-B's scale on both gains at trace `k`: `1 - a` at rest, 1 driven, `n` 0 the mutant."""
    if a == 0.0:
        return 1.0
    if n == 0.0 or k <= 0.0:
        return 1.0 - a
    return 1.0 - a / (1.0 + (k / k_half) ** n)


@njit(cache=True)
def _lag(x: float, y: float, dt: float) -> float:
    """int_0^dt exp(-y (dt - s)) exp(-x s) ds: a decaying input through a decaying state."""
    if x == y:
        return dt * np.exp(-x * dt)
    return (np.exp(-x * dt) - np.exp(-y * dt)) / (y - x)


@njit(cache=True)
def _cleared(d0: float, dt: float, km: float, vmax: float) -> float:
    """D after dt under dD/dt = -vmax D / (km + D), the implicit solution to a relative 1e-15."""
    # (d0 - D) + km ln(d0 / D) = vmax dt, solved for u = ln(d0 / D): the residual rises with u
    # and is negative at z / (d0 + km), positive at z / km, so Newton runs inside that bracket.
    if d0 <= 0.0 or dt <= 0.0:
        return d0
    z = vmax * dt
    lo, hi = z / (d0 + km), z / km
    if lo > 700.0:  # noqa: PLR2004 - exp(-700) is float64's floor
        return 0.0
    u = lo
    for _ in range(NEWTON):
        e = np.exp(-u)
        residual = -d0 * np.expm1(-u) + km * u - z
        if residual > 0.0:
            hi = u
        else:
            lo = u
        step = residual / (d0 * e + km)
        if abs(step) <= 1e-15 * u:
            break
        u -= step
        if not lo < u < hi:
            u = 0.5 * (lo + hi)
    return d0 * np.exp(-u)


@njit(cache=True)
def _read(d: float, n: float, k: float) -> float:
    """The receptor read of D: D itself, or D^n / (K^n + D^n) through the logistic in log D."""
    if n == 0.0:
        return d
    if d <= 0.0:
        return 0.0
    x = n * (np.log(d) - np.log(k))
    return 1.0 / (1.0 + np.exp(-x)) if x >= 0.0 else np.exp(x) / (1.0 + np.exp(x))


@njit(cache=True)
def _transduced(  # noqa: PLR0913 - numba takes flat arrays
    i, c, dt, k0, d0, g0, dop, g, ip3, camp, er, alpha, beta, consts, camp_on, ip3_on, coin,
    touched, hits, n_hits,
):  # fmt: skip
    """(i, c) over dt with D exact at every node and the drives by composite Gauss-Legendre."""
    # The coincidence integral, the cascade and cAMP are linear functionals of the read
    # a(D(s)), integrated on sub-intervals of half the shortest constant (numerical-findings.md).
    cs = consts[c]  # this compartment's column of the constants table (`Rule.per_compartment`)
    tau_k, tau_d, tau_i, tau_a, tau_e, camp_d, eta_a = (
        cs[0], cs[1], cs[2], cs[3], cs[4], cs[5], cs[6],
    )  # fmt: skip
    km, vmax, n_hill, k_hill = cs[9], cs[10], cs[11], cs[12]
    gate_a, gate_k, gate_n = cs[13], cs[14], cs[15]
    tau_low = km / vmax if km > 0.0 else tau_d
    h = 0.5 * min(tau_low, tau_i, tau_k, tau_a)
    r, ra, rk = 1.0 / tau_i, 1.0 / tau_a, 1.0 / tau_k
    acc = sg = si = sa = 0.0
    a, d = 0.0, d0
    while a < dt and d > FLUSH:
        b = min(a + h, dt)
        hh = b - a
        q = 0 if hh > 0.5 * h else 1 if hh > h / 16.0 else 2
        for j in range(GL_N[q]):
            s = a + 0.5 * hh * (1.0 + GL_X[q, j])
            w = 0.5 * hh * GL_W[q, j]
            ds = _cleared(d, s - a, km, vmax) if km > 0.0 else d * np.exp(-(s - a) / tau_d)
            x = _read(ds, n_hill, k_hill)
            kk = k0 * np.exp(-s * rk)
            # The gate scales the coincidence at every node, where the trace is already exact.
            kx = _gate(kk, gate_a, gate_k, gate_n) * kk * x
            back = dt - s
            e_i = np.exp(-back * r)
            acc += w * kx
            sg += w * e_i * x
            si += w * back * e_i * x
            sa += w * np.exp(-back * ra) * (kx + camp_d * x)
        d = _cleared(d, hh, km, vmax) if km > 0.0 else d * np.exp(-hh / tau_d)
        a = b
    a_i = np.exp(-dt * r)
    coin[i, c] += acc
    f = np.exp(-eta_a * acc)
    if f != 1.0:  # the map moved, so `apply` composes this pair; f 1 leaves it the identity
        _touch(i, c, touched, hits, n_hits)
    alpha[i, c] *= f
    beta[i, c] *= f
    if camp_on:
        camp[i, c] = camp[i, c] * np.exp(-dt * ra) + sa
    if ip3_on:
        g[i, c] = g0 * a_i + r * sg
        ip3[i, c] = ip3[i, c] * a_i + g0 * r * dt * a_i + r * r * si
    dop[i, c] = d if d > FLUSH else 0.0
    er[i, c] *= np.exp(-dt / tau_e)


@njit(cache=True)
def _advance(  # noqa: PLR0913 - numba takes flat arrays
    i, c, t, k, tk, dop, g, ip3, camp, er, alpha, beta, ts, consts, camp_on, ip3_on, touched,
    coin, hits, n_hits,
):  # fmt: skip
    """(i, c) from its stamp to t in closed form: the drives and the observables accrue."""
    cs = consts[c]  # this compartment's column of the constants table (`Rule.per_compartment`)
    tau_k, tau_d, tau_i, tau_a, tau_e, camp_d, eta_a = (
        cs[0], cs[1], cs[2], cs[3], cs[4], cs[5], cs[6],
    )  # fmt: skip
    dt = t - ts[i, c]
    if dt <= 0.0:
        return
    ts[i, c] = t
    d0, g0 = dop[i, c], g[i, c]
    if d0 == 0.0 and g0 == 0.0 and ip3[i, c] == 0.0 and camp[i, c] == 0.0 and er[i, c] == 0.0:
        return  # nothing to decay and nothing to accrue
    k0 = k[i] * np.exp(-(ts[i, c] - dt - tk[i]) / tau_k)  # the KC trace at the interval's start
    if cs[9] > 0.0 or cs[11] > 0.0:  # the transduction: no closed form while D lasts
        if d0 > FLUSH:
            _transduced(i, c, dt, k0, d0, g0, dop, g, ip3, camp, er, alpha, beta, consts,
                        camp_on, ip3_on, coin, touched, hits, n_hits)  # fmt: skip
            return
        d0 = 0.0  # spent: the forms below decay the cascade and the observables alone
    d, r, kd = 1.0 / tau_d, 1.0 / tau_i, 1.0 / tau_k + 1.0 / tau_d
    a_d, a_i = np.exp(-dt * d), np.exp(-dt * r)
    acc = k0 * d0 * -np.expm1(-dt * kd) / kd  # the coincidence integral over the interval
    # The gate at the interval's start: a no-op under a transducing rule, which spends `d0`
    # above, and the linear path's declared approximation (research/learning/interference.md).
    acc *= _gate(k0, cs[13], cs[14], cs[15])
    coin[i, c] += acc
    f = np.exp(-eta_a * acc)
    if f != 1.0:  # only a factor off 1 moves the map; a pair with no dopamine keeps alpha 1
        _touch(i, c, touched, hits, n_hits)
    alpha[i, c] *= f
    beta[i, c] *= f
    if camp_on:  # cAMP: fed by the coincidence k D and the DAN-alone term beta D
        camp[i, c] = camp[i, c] * np.exp(-dt / tau_a) + d0 * (
            k0 * _lag(kd, 1.0 / tau_a, dt) + camp_d * _lag(d, 1.0 / tau_a, dt)
        )
    if ip3_on:  # the two-stage cascade D -> G -> I at one constant
        e21 = r * _lag(d, r, dt)
        if r == d:
            e31 = 0.5 * r * r * dt * dt * a_i
        else:
            e31 = r * r * (_lag(d, r, dt) - dt * a_i) / (r - d)
        g[i, c] = g0 * a_i + d0 * e21
        ip3[i, c] = ip3[i, c] * a_i + g0 * r * dt * a_i + d0 * e31
    dop[i, c] = d0 * a_d
    er[i, c] *= np.exp(-dt / tau_e)


@njit(cache=True)
def _observe(  # noqa: PLR0913 - numba takes flat arrays
    t, kind, row, t1, k, tk, dop, g, ip3, camp, er, alpha, beta, ts, ptr, target, label, dose,
    consts, camp_on, ip3_on, sweep, touched, coin, reads, n_reads, hits, n_hits, lo, hi,
):  # fmt: skip
    """The launch's KC (kind 0) and DAN (kind 1) spikes in time order, then every pair to t1."""
    # Rows outside [lo, hi) belong to another thread's block. `reads` logs each KC spike's read as
    # (pair, gated IP3, coincidence so far) for `learning.Replay`: `eta_e` times it is the exponent.
    ncomp = dop.shape[1]
    log = reads.shape[0] > 0
    for q in range(t.size):
        if kind[q] == 0:  # a KC spike reads the IP3 each compartment holds, then its trace jumps
            i = row[q]
            if i < lo or i >= hi:
                continue
            for c in range(ncomp):
                # The gate reads the trace this spike leaves (a first spike is weak, a driven
                # cell's later ones are not); the jump comes after the loop, `tau_k` is column 0's.
                scale = _gate(
                    k[i] * np.exp(-(t[q] - tk[i]) / consts[c, 0]) + 1.0, consts[c, 13],
                    consts[c, 14], consts[c, 15],
                )  # fmt: skip
                ee = consts[c, 7] * scale
                _advance(
                    i,
                    c,
                    t[q],
                    k,
                    tk,
                    dop,
                    g,
                    ip3,
                    camp,
                    er,
                    alpha,
                    beta,
                    ts,
                    consts,
                    camp_on,
                    ip3_on,
                    touched,
                    coin,
                    hits,
                    n_hits,
                )
                if log:
                    m = n_reads[0]
                    n_reads[0] = m + 1
                    if m < reads.shape[0]:
                        reads[m, 0] = i * ncomp + c
                        reads[m, 1] = scale * ip3[i, c]
                        reads[m, 2] = coin[i, c]  # the coincidence integral so far
                f = np.exp(-ee * ip3[i, c])
                if ee * ip3[i, c] != 0.0:
                    _touch(i, c, touched, hits, n_hits)
                alpha[i, c] *= f
                beta[i, c] = beta[i, c] * f + consts[c, 8] * -np.expm1(-ee * ip3[i, c])
                er[i, c] += ip3[i, c]
            k[i] = k[i] * np.exp(-(t[q] - tk[i]) / consts[0, 0]) + 1.0
            tk[i] = t[q]
        else:  # a DAN spike doses each of its targets
            j = row[q]
            for e in range(ptr[j], ptr[j + 1]):
                i, c = target[e], label[e]
                if i < lo or i >= hi:
                    continue
                _advance(
                    i,
                    c,
                    t[q],
                    k,
                    tk,
                    dop,
                    g,
                    ip3,
                    camp,
                    er,
                    alpha,
                    beta,
                    ts,
                    consts,
                    camp_on,
                    ip3_on,
                    touched,
                    coin,
                    hits,
                    n_hits,
                )
                dop[i, c] += dose[e]
    if not sweep:
        return
    for i in range(lo, hi):
        for c in range(ncomp):
            _advance(
                i, c, t1, k, tk, dop, g, ip3, camp, er, alpha, beta, ts, consts, camp_on, ip3_on,
                touched, coin, hits, n_hits,
            )  # fmt: skip


@njit(cache=True, parallel=True)
def _observe_all(  # noqa: PLR0913 - numba takes flat arrays
    ptr_b, t, kind, row, t1, k, tk, dop, g, ip3, camp, er, alpha, beta, ts, ptr, target, label,
    dose, consts, camp_on, ip3_on, sweep, touched, coin, reads, n_reads, hits, n_hits, bounds,
    live,
):  # fmt: skip
    """Every live replicate's record over every row block, `ptr_b` its events, one thread each."""
    parts = bounds.size - 1
    for job in prange((ptr_b.size - 1) * parts):
        b, q = job // parts, job % parts
        if not live[b]:  # a frozen twin: no event and no sweep, so nothing moves
            continue
        a, z = ptr_b[b], ptr_b[b + 1]
        _observe(
            t[a:z], kind[a:z], row[a:z], t1, k[b], tk[b], dop[b], g[b], ip3[b], camp[b],
            er[b], alpha[b], beta[b], ts[b], ptr, target, label, dose, consts, camp_on, ip3_on,
            sweep, touched[b], coin[b], reads[job], n_reads[job], hits[b, q], n_hits[b, q],
            bounds[q], bounds[q + 1],
        )  # fmt: skip


def dose_groups(comp: Compartments) -> tuple[np.ndarray, ...]:
    """The dosed pairs grouped by column and dose list, which share D, G and IP3 exactly."""
    # Returns each pair's group (N, C) or -1, each group's doses as a CSR of DAN row in the
    # kernel's `fired` and amount in the order a pair takes them, and each group's column.
    if not comp.dose.size:
        return NO_GROUPS
    n, ncomp = comp.kcs.size, len(COMPARTMENTS)
    dan = np.repeat(np.arange(comp.dans.size), np.diff(comp.ptr))
    at = np.lexsort((dan, comp.target))  # a row's doses in ascending DAN, as the kernel walks
    pair = comp.target[at] * ncomp + comp.label[at]
    order = np.argsort(pair, kind="stable")
    pair, dans, amts = pair[order], dan[at][order], comp.dose[at][order]
    starts = np.flatnonzero(np.r_[True, pair[1:] != pair[:-1]])
    group_of, keys, doses = np.full(n * ncomp, -1, np.int32), {}, []
    for a, z in zip(starts, np.r_[starts[1:], pair.size], strict=True):
        key = (int(pair[a] % ncomp), dans[a:z].tobytes(), amts[a:z].tobytes())
        if key not in keys:
            keys[key] = len(doses)
            doses.append((dans[a:z], amts[a:z]))
        group_of[pair[a]] = keys[key]
    ptr = np.r_[0, np.cumsum([d.size for d, _ in doses])].astype(np.int64)
    return (
        group_of.reshape(n, ncomp),
        ptr,
        (n + np.concatenate([d for d, _ in doses])).astype(np.int32),
        np.concatenate([a for _, a in doses]),
        np.array([k[0] for k in keys], np.int32),
    )


NO_GROUPS = (np.empty(0, np.int32), np.zeros(1, np.int64), np.empty(0, np.int32), np.empty(0),
             np.empty(0, np.int32))  # fmt: skip


@dataclass
class Rule:
    """The constants, the arm, and every trace per replicate on the session's clock."""

    comp: Compartments
    arm: str
    consts: tuple[float, ...]  # time constants, cAMP drive, gains under the arm, ceiling
    w: np.ndarray  # (B, E, C) independent strengths; unlabelled contacts remain anatomical
    k: np.ndarray  # (B, N) each KC's calcium trace at its stamp `tk`
    tk: np.ndarray
    dop: np.ndarray  # (B, N, C) dopamine, then the cascade g and ip3, at the stamp `ts`
    g: np.ndarray
    ip3: np.ndarray
    alpha: np.ndarray  # (B, N, C) affine map since `apply`: w -> alpha w + beta
    beta: np.ndarray
    camp: np.ndarray  # (B, N, C) the observables beside them: cAMP and ER calcium release
    er: np.ndarray
    ts: np.ndarray
    # (B, N, C) the pairs whose affine map moved since `apply`, and only those: a swept pair
    # with no dopamine keeps alpha 1 and beta 0, so composing it is the identity.
    touched: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), bool))
    # (B, blocks, pairs) those pairs' flat indices, so `apply` reads a list and scans no array
    hits: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), np.int64))
    n_hits: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 1), np.int64))
    # (B, N, C) the coincidence integral accrued since `reset_reads`, the replay's depression
    coin: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    # (B, E) each edge's efficacy, `factor`, kept current by `apply` and `refresh`
    factors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float32))
    # (B, E) the edges whose efficacy changed since `updates` handed them to the kernel
    dirty: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))
    # (B,) the replicates the rule writes. A frozen twin is False: never observed or swept,
    # skipped by the kernel's rule passes, its strengths and efficacy held at their start,
    # so it shares every launch with the live replicate whose rasters it takes
    live: np.ndarray = field(default_factory=lambda: np.ones(0, bool))
    watch: tuple[np.ndarray, int] | None = None  # (KC rows, compartment column) sampled per launch
    samples: list = field(default_factory=list)  # (t1, mean cAMP, mean ER) per replicate per launch
    swept: float = T_START  # session time of the last sweep of every pair to a launch's end
    # per replicate, `observe(reads=True)`'s log per KC spike: (pair, the gated IP3 read, the
    # coincidence so far), so `eta_e` times the second column is the update's own exponent
    reads: list = field(default_factory=list)
    # (C, 16) the constants by compartment column, `consts` on every column until
    # `per_compartment` gives a column its own (research/learning/bank.md)
    _by_col: np.ndarray | None = field(default=None, repr=False, compare=False)
    _csr: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)
    _view: DeviceView | None = field(default=None, repr=False, compare=False)
    normalizer: float = 1.0

    @classmethod
    def new(
        cls, comp: Compartments, replicates: int, arm: str = "wt", rule: dict | None = None
    ) -> Rule:
        """Every trace at zero on `comp` for `replicates` brains under `arm`, `rule` or RULE."""
        rule = RULE if rule is None else rule
        if arm not in ARMS:
            msg = f"arm {arm!r} is not one of {ARMS}"
            raise ValueError(msg)
        if "form" in rule:  # 9R's causal transduction, its own event loop on the same state
            from learn2fly.learning import causal  # noqa: PLC0415 - causal builds on this module

            return causal.CausalRule.blank(comp, replicates, arm, causal.consts(rule, arm))
        consts = tuple(float(rule[key]) for key in ("tau_k", "tau_d", "tau_i", "tau_a", "tau_e",
                                                     "beta"))  # fmt: skip
        eta = (0.0 if arm == "dopr1" else float(rule["eta_a"]), float(rule["eta_e"]))
        consts += (*eta, float(rule["w_max"]))
        consts += tuple(float(rule.get(key, 0.0)) for key in (*TRANSDUCTION, *GATE))
        return cls.blank(comp, replicates, arm, consts)

    @classmethod
    def blank(cls, comp: Compartments, replicates: int, arm: str,
              consts: tuple[float, ...]) -> Rule:  # fmt: skip
        """Every trace at zero and every strength at W_START under `consts`."""
        n, c, e = comp.kcs.size, len(COMPARTMENTS), comp.edges.size
        parts = partitions(replicates)
        zeros = lambda *shape: np.zeros((replicates, *shape))  # noqa: E731 - a local alias
        return cls(
            comp, arm, consts, np.full((replicates, e, c), W_START), zeros(n),
            np.full((replicates, n), T_START), zeros(n, c), zeros(n, c), zeros(n, c), np.ones((replicates, n, c)),
            zeros(n, c), zeros(n, c), zeros(n, c), np.full((replicates, n, c), T_START),
            np.zeros((replicates, n, c), bool),
            np.zeros((replicates, parts, -(-n // parts) * c), np.int64),
            np.zeros((replicates, parts, 1), np.int64), zeros(n, c),
            np.ones((replicates, e), np.float32), np.ones((replicates, e), bool),
            np.ones(replicates, bool),
        )  # fmt: skip

    @property
    def states(self) -> int:
        """The dynamical states per replicate that feed the efficacy: k, then D, G and I."""
        n, c = self.dop.shape[1:]
        return n + 3 * n * c + int(np.count_nonzero(self.comp.share))

    @property
    def nbytes(self) -> int:
        """Bytes per replicate a backend carries: every DEVICE_STATE array and the factor."""
        # The memory account beside `states`, the information one (experiments.md "Two accounts").
        b = self.w.shape[0]
        return sum(getattr(self, name).nbytes for name in (*DEVICE_STATE, "factors")) // b

    def factor(self, b: int) -> np.ndarray:
        """Replicate b's efficacy per plastic edge, float32, the kernels' factor: read-only."""
        # Kept current by `apply`; a direct write to `w` is followed by `refresh`.
        out = self.factors[b].view()
        out.flags.writeable = False
        return out

    def refresh(self) -> None:
        """Every replicate's efficacy from `w` in full, after a direct write to the strengths."""
        self.factors[:] = (1 + (self.comp.share * (self.w / self.normalizer - 1)).sum(-1)).astype(np.float32)
        self.dirty[:] = True

    def updates(self, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Replicate b's plastic columns whose efficacy changed since the last call, and it."""
        cols = np.flatnonzero(self.dirty[b])
        self.dirty[b, cols] = False
        return cols, self.factors[b, cols]

    def loop(  # noqa: PLR0913 - the sorted events and the event loop's outputs
        self, ptr_b: np.ndarray, t: np.ndarray, kind: np.ndarray, row: np.ndarray, t1: float,
        log: np.ndarray, n_reads: np.ndarray, bounds: np.ndarray, *, sweep: bool,
    ) -> None:  # fmt: skip
        """The event loop over every replicate's sorted events; a rule form replaces it."""
        comp, on = self.comp, (self.arm != "dopr1", self.arm not in ("dopr2", "gq"))
        _observe_all(
            ptr_b, t, kind, row, t1, self.k, self.tk, self.dop, self.g, self.ip3,
            self.camp, self.er, self.alpha, self.beta, self.ts, comp.ptr, comp.target,
            comp.label, comp.dose, self.by_col, *on, sweep, self.touched, self.coin, log,
            n_reads, self.hits, self.n_hits, bounds, self.live,
        )  # fmt: skip

    def observe(
        self, spikes: Sequence[lif.Spikes], t1: float, *, sweep: bool = True, reads: bool = False
    ) -> None:  # fmt: skip
        """The launch's spikes through the event loop; `sweep` advances every pair to t1."""
        # Without `sweep` the pairs without events wait, unless SWEEP_MS has passed since the
        # last sweep or the observables are watched. `reads` logs every KC spike's read.
        comp = self.comp
        sweep = sweep or self.watch is not None or t1 - self.swept >= SWEEP_MS
        # One filter and one sort for the batch: a 2 ms launch carries a handful of events, so
        # ten numpy calls a replicate cost more than the loop. `lexsort` is stable, as before.
        b = len(spikes)
        at = np.repeat(np.arange(b), [rec.neuron.size for rec in spikes])
        nrn = np.concatenate([rec.neuron for rec in spikes])
        t_all = np.concatenate([rec.t_ms for rec in spikes])
        kc, dan = comp.kc_of[nrn], comp.dan_of[nrn]
        keep = np.flatnonzero(((kc >= 0) | (dan >= 0)) & self.live[at])  # a twin's are dropped
        keep = keep[np.lexsort((t_all[keep], at[keep]))]  # replicate major, time inside it
        is_dan = dan[keep] >= 0
        t, kind = np.ascontiguousarray(t_all[keep]), is_dan.astype(np.int8)
        row = np.where(is_dan, dan[keep], kc[keep]).astype(np.int64)
        counts = np.bincount(at[keep], minlength=b)
        ptr_b = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        parts = self.hits.shape[1]
        bounds = row_bounds(self.dop.shape[1], parts)
        cap = int(np.bincount(at[keep][~is_dan], minlength=b).max()) * self.dop.shape[2] \
            if reads else 0  # fmt: skip
        log = np.empty((b * parts, cap, 3))
        n_reads = np.zeros((b * parts, 1), np.int64)
        self.loop(ptr_b, t, kind, row, float(t1), log, n_reads, bounds, sweep=sweep)
        if reads:  # one log per replicate, its row blocks in order, each pair's reads in time
            self.reads += [
                np.concatenate(
                    [log[r * parts + q, : n_reads[r * parts + q, 0]] for q in range(parts)]
                )
                for r in range(b)  # fmt: skip
            ]
        if sweep:
            self.swept = float(t1)
        if self.watch is not None:
            rows, col = self.watch
            self.samples.append(
                (t1, self.camp[:, rows, col].mean(1), self.er[:, rows, col].mean(1))
            )

    @property
    def ceiling(self) -> float:
        return self.consts[8]

    @property
    def frozen(self) -> bool:
        """No event moves a strength: no live replicate, or both gains zero and nothing watching."""
        return not self.live.any() or (not self.by_col[:, 6:8].any() and self.watch is None)

    @property
    def by_col(self) -> np.ndarray:
        """(C, 16) the constants the event loop reads by compartment column."""
        if self._by_col is None:
            self._by_col = np.tile(np.array(self.consts), (self.dop.shape[2], 1))
        return self._by_col

    @property
    def varied(self) -> bool:
        """Whether any compartment column carries constants of its own."""
        return self._by_col is not None and not (self._by_col == self._by_col[0]).all()

    def per_compartment(self, rules: dict[str, dict]) -> None:
        """Give each named compartment column its own constants, `Rule.new`'s keys and arm."""
        # One rule form, different constants per compartment (research/learning/bank.md). The
        # KC calcium trace is the cell's own and the ceiling bounds `apply`, so both are shared.
        table = np.tile(np.array(self.consts), (self.dop.shape[2], 1))
        for name, rule in rules.items():
            table[COMPARTMENTS.index(name)] = Rule.new(self.comp, 1, self.arm, rule).consts
        for at, what in (
            (0, "tau_k, the KC's own calcium trace"),
            (8, "the ceiling `apply` clips"),
        ):
            if (table[:, at] != self.consts[at]).any():
                msg = f"{what} is one value for every compartment, not a per-compartment constant"
                raise ValueError(msg)
        self._by_col = table
        self._view = None

    @property
    def gated(self) -> bool:
        """Whether the mAChR-B gate is on: the absent arm multiplies both gains by one."""
        return self.consts[13] != 0.0

    def edges_of(self) -> tuple[np.ndarray, np.ndarray]:
        """CSR from KC row to its plastic edges: `idx[ptr[i]:ptr[i + 1]]`."""
        if self._csr is None:
            rows = self.comp.kc_row
            order = np.argsort(rows, kind="stable")
            ptr = np.searchsorted(rows[order], np.arange(self.comp.kcs.size + 1))
            self._csr = (ptr.astype(np.int64), order.astype(np.int64))
        return self._csr

    def apply(self) -> None:
        """Compose the event-ordered map on the touched pairs' labelled strengths, then reset it."""
        # An untouched pair holds alpha 1 and beta 0, so composing it is the identity: the
        # touched ones alone equal the dense composition bit for bit (tests/test_plasticity.py).
        ncomp = self.dop.shape[2]
        counts = self.n_hits[..., 0]
        if not counts.any():
            return
        b = np.repeat(np.arange(counts.shape[0]), counts.sum(1))
        pairs = np.concatenate([self.hits[r, q, : counts[r, q]]
                                for r in range(counts.shape[0])
                                for q in range(counts.shape[1])])  # fmt: skip
        i, c = pairs // ncomp, pairs % ncomp
        self.n_hits[:] = 0
        ptr, idx = self.edges_of()
        share, n_edges = self.comp.share, self.w.shape[1]
        count = ptr[i + 1] - ptr[i]
        ramp = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
        e = idx[np.repeat(ptr[i], count) + ramp]
        bb, ii, cc = (np.repeat(x, count) for x in (b, i, c))
        keep = share[e, cc] > 0
        bb, ii, cc, e = bb[keep], ii[keep], cc[keep], e[keep]
        self.w[bb, e, cc] = np.clip(
            self.alpha[bb, ii, cc] * self.w[bb, e, cc] + self.beta[bb, ii, cc], 0.0, self.ceiling
        )  # bound the last rounding bit too
        self.alpha[b, i, c] = 1.0
        self.beta[b, i, c] = 0.0
        self.touched[b, i, c] = False
        pair = np.unique(bb * n_edges + e)
        bb, e = pair // n_edges, pair % n_edges
        self.factors[bb, e] = (1 + (share[e] * (self.w[bb, e] / self.normalizer - 1)).sum(-1)).astype(np.float32)
        self.dirty[bb, e] = True

    def saturated(self) -> int:
        """Labelled strengths within 1% of either bound, summed over replicates."""
        ceiling = self.ceiling
        return int(
            (
                ((self.w <= 0.01 * ceiling) | (self.w >= 0.99 * ceiling)) & (self.comp.share > 0)
            ).sum()
        )

    def device_view(self) -> DeviceView:
        """This rule for a backend that advances it in the launch (gpu-design.md, milestone 5)."""
        # The maps follow the compartments and the arm, both fixed for a rule's life, and the
        # state entries are the rule's own arrays, so one view serves every experience.
        if self.gated or self.varied:
            # The device rule stays as step 4 froze it: the gate and per-compartment constants
            # are host-only, since a device arm would silently run ungated on one vector.
            msg = ("the gate and per-compartment constants have no device path: set "
                   "parallel.RULE_ON_DEVICE = False")  # fmt: skip
            raise ValueError(msg)
        if self._view is None:
            # the 13 the kernel reads: the gate above it is host-only and never reaches a launch
            self._view = self._maps(np.array(self.consts[:13]), NO_M2, np.empty(0),
                                    np.empty(0, np.int32), factored=True)  # fmt: skip
        return self._view

    def _maps(self, consts: np.ndarray, m2: dict, collocation: np.ndarray, first: np.ndarray,
              *, factored: bool) -> DeviceView:  # fmt: skip
        """The view over this rule's own arrays under `consts`, M2's arrays beside them."""
        # A DAN's doses are regrouped by the KC row they land on, ascending DAN inside a row,
        # which is the order the spike record delivers them in; the edges are `edges_of`.
        comp = self.comp
        n = comp.kcs.size
        dan = np.repeat(np.arange(comp.dans.size), np.diff(comp.ptr))
        at = np.lexsort((dan, comp.target))
        dose_ptr = np.searchsorted(comp.target[at], np.arange(n + 1)).astype(np.int64)
        edge_ptr, edge_of = self.edges_of()
        rule_row = np.where(
            comp.kc_of >= 0, comp.kc_of, np.where(comp.dan_of >= 0, n + comp.dan_of, -1)
        ).astype(np.int32)
        return DeviceView(
            {**{name: getattr(self, name) for name in DEVICE_STATE}, **m2}, consts,
            rule_row, dose_ptr, (n + dan[at]).astype(np.int32),
            comp.label[at].astype(np.int32), comp.dose[at], edge_ptr.astype(np.int64),
            edge_of.astype(np.int32), comp.share, n + comp.dans.size,
            self.arm != "dopr1", self.arm not in ("dopr2", "gq"), collocation, first,
            dose_groups(comp) if factored else NO_GROUPS, self.live, self.normalizer,
        )  # fmt: skip

    def _fork_arrays(self) -> dict[str, np.ndarray]:
        return {k: v for k, v in vars(self).items() if isinstance(v, np.ndarray) and k != "_by_col"}

    @property
    def fork_nbytes(self) -> int:
        """Array bytes copied for one branch, including scratch state for every replicate."""
        return sum(v.nbytes for v in self._fork_arrays().values())

    def tile(self, branches: int) -> Rule:
        """`branches` copies of every replicate's state, branch-major, for a forked session."""
        arrays = {k: np.concatenate([v] * branches) for k, v in self._fork_arrays().items()}
        return replace(self, samples=[], reads=[], _view=None, **arrays)

    def copy(self) -> Rule:
        arrays = {k: v.copy() for k, v in vars(self).items() if isinstance(v, np.ndarray)}
        # the view holds this rule's own arrays, so a copy builds its own on first use
        return replace(self, samples=list(self.samples), reads=list(self.reads), _view=None,
                       **arrays)  # fmt: skip


def rule_hash(rule: dict | None = None) -> str:
    """The constants' content hash, printed beside every run they enter."""
    return model_identity.digest(RULE if rule is None else rule)
