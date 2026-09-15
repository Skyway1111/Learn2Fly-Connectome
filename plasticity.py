"""Bounded strengths per KC-to-MBON pair and compartment from KC and DAN spike times."""

# The rule and its sources: research/learning/bounded-rule.md.

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import pandas as pd
from numba import njit

import build_mb_synapses
import conditioning
import model_identity

if TYPE_CHECKING:
    from collections.abc import Sequence

    import connectome
    import lif

COMPARTMENTS = build_mb_synapses.COMPARTMENTS
ARMS = ("wt", "dopr1", "dopr2", "gq")  # each receptor arm deletes its branch and nothing else
DOSES = ("uniform", "anatomical")
# Time constants from step 2; bounded gains from data/learning-fit-step3.log, f2b7d5b8990682a9.
W_MAX = 8.0  # declared ceiling, checked against the fitted backward point's floor
RULE = {
    "w_max": W_MAX,
    "tau_k": 3000.0,  # the KC calcium trace's decay: the Fig 5E shapes, the grid's cap
    "tau_d": 1899.03,  # the dopamine trace's: Fig 5C's two GRAB decays
    "tau_i": 500.0,  # the two-stage IP3 cascade's one constant: the Fig 5E shapes
    "eta_a": 2.15428e-05,  # depression per ms of coincidence, Fig 6E forward on g4 contacts
    "eta_e": 0.0277321,  # potentiation per IP3 unit, Fig 6E backward on g4 contacts
    "tau_a": 2576.75,  # cAMP's decay, an observable: Fig 5D's 0 s trace
    "tau_e": 6425.63,  # ER calcium's return, an observable: Fig 5D's -1.2 s trace
    "beta": 5.12516,  # the DAN-alone cAMP drive, an observable: Fig 5E's level at 6 s
}
T_START = -1e9  # ms, every trace's stamp before its first event: finite, so no inf arithmetic
MAJORITY = 0.5  # a DAN sits on the right when this share of its KC targets' somas do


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
    c: connectome.Connectome, circ: conditioning.Circuit, dose: str = "uniform"
) -> Compartments:
    """From the synapse file: shares per edge, and per DAN cell its compartments, side and dose."""
    # A DAN doses the compartments its type tiles on its KC targets' majority soma side; both
    # doses put one unit per full pulse on the compartment's KCs (timing-rule.md "The rule").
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
        np.concatenate(amount),
        kc_of,
        dan_of,
    )


@njit(cache=True)
def _lag(x: float, y: float, dt: float) -> float:
    """int_0^dt exp(-y (dt - s)) exp(-x s) ds: a decaying input through a decaying state."""
    if x == y:
        return dt * np.exp(-x * dt)
    return (np.exp(-x * dt) - np.exp(-y * dt)) / (y - x)


@njit(cache=True)
def _advance(  # noqa: PLR0913 - numba takes flat arrays
    i, c, t, k, tk, dop, g, ip3, camp, er, alpha, beta, ts, consts, camp_on, ip3_on
):  # fmt: skip
    """(i, c) from its stamp to t in closed form: the drives and the observables accrue."""
    tau_k, tau_d, tau_i, tau_a, tau_e, camp_d, eta_a, _eta_e, _w_max = consts
    dt = t - ts[i, c]
    if dt <= 0.0:
        return
    ts[i, c] = t
    d0, g0 = dop[i, c], g[i, c]
    if d0 == 0.0 and g0 == 0.0 and ip3[i, c] == 0.0 and camp[i, c] == 0.0 and er[i, c] == 0.0:
        return  # nothing to decay and nothing to accrue
    k0 = k[i] * np.exp(-(ts[i, c] - dt - tk[i]) / tau_k)  # the KC trace at the interval's start
    d, r, kd = 1.0 / tau_d, 1.0 / tau_i, 1.0 / tau_k + 1.0 / tau_d
    a_d, a_i = np.exp(-dt * d), np.exp(-dt * r)
    f = np.exp(-eta_a * k0 * d0 * -np.expm1(-dt * kd) / kd)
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
    consts, camp_on, ip3_on,
):  # fmt: skip
    """The launch's KC (kind 0) and DAN (kind 1) spikes in time order, then every pair to t1."""
    n, ncomp = dop.shape
    for q in range(t.size):
        if kind[q] == 0:  # a KC spike reads the IP3 each compartment holds, then its trace jumps
            i = row[q]
            for c in range(ncomp):
                _advance(i, c, t[q], k, tk, dop, g, ip3, camp, er, alpha, beta, ts, consts, camp_on, ip3_on)
                f = np.exp(-consts[7] * ip3[i, c])
                alpha[i, c] *= f
                beta[i, c] = beta[i, c] * f + consts[8] * -np.expm1(-consts[7] * ip3[i, c])
                er[i, c] += ip3[i, c]
            k[i] = k[i] * np.exp(-(t[q] - tk[i]) / consts[0]) + 1.0
            tk[i] = t[q]
        else:  # a DAN spike doses each of its targets
            j = row[q]
            for e in range(ptr[j], ptr[j + 1]):
                i, c = target[e], label[e]
                _advance(i, c, t[q], k, tk, dop, g, ip3, camp, er, alpha, beta, ts, consts, camp_on, ip3_on)
                dop[i, c] += dose[e]
    for i in range(n):
        for c in range(ncomp):
            _advance(i, c, t1, k, tk, dop, g, ip3, camp, er, alpha, beta, ts, consts, camp_on, ip3_on)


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
    watch: tuple[np.ndarray, int] | None = None  # (KC rows, compartment column) sampled per launch
    samples: list = field(default_factory=list)  # (t1, mean cAMP, mean ER) per replicate per launch

    @classmethod
    def new(
        cls, comp: Compartments, replicates: int, arm: str = "wt", rule: dict | None = None
    ) -> Rule:
        """Every trace at zero on `comp` for `replicates` brains under `arm`, `rule` or RULE."""
        rule = RULE if rule is None else rule
        if arm not in ARMS:
            msg = f"arm {arm!r} is not one of {ARMS}"
            raise ValueError(msg)
        consts = tuple(float(rule[key]) for key in ("tau_k", "tau_d", "tau_i", "tau_a", "tau_e",
                                                     "beta"))  # fmt: skip
        eta = (0.0 if arm == "dopr1" else float(rule["eta_a"]), float(rule["eta_e"]))
        consts += (*eta, float(rule["w_max"]))
        n, c = comp.kcs.size, len(COMPARTMENTS)
        zeros = lambda *shape: np.zeros((replicates, *shape))  # noqa: E731 - a local alias
        return cls(
            comp, arm, consts, np.ones((replicates, comp.edges.size, c)), zeros(n),
            np.full((replicates, n), T_START), zeros(n, c), zeros(n, c), zeros(n, c), np.ones((replicates, n, c)),
            zeros(n, c), zeros(n, c), zeros(n, c), np.full((replicates, n, c), T_START),
        )  # fmt: skip

    @property
    def states(self) -> int:
        """The dynamical states per replicate that feed the efficacy: k, then D, G and I."""
        n, c = self.dop.shape[1:]
        return n + 3 * n * c + int(np.count_nonzero(self.comp.share))

    def factor(self, b: int) -> np.ndarray:
        """Replicate b's efficacy per plastic edge, float32, the kernels' factor."""
        return (1 + (self.comp.share * (self.w[b] - 1)).sum(-1)).astype(np.float32)

    def observe(self, spikes: Sequence[lif.Spikes], t1: float) -> None:
        """The launch's spikes on session time through the event loop, every trace to t1."""
        comp = self.comp
        on = (self.arm != "dopr1", self.arm not in ("dopr2", "gq"))
        for b, s in enumerate(spikes):
            kc, dan = comp.kc_of[s.neuron], comp.dan_of[s.neuron]
            keep = np.flatnonzero((kc >= 0) | (dan >= 0))
            keep = keep[np.argsort(s.t_ms[keep], kind="stable")]
            is_dan = dan[keep] >= 0
            _observe(
                s.t_ms[keep].astype(np.float64), is_dan.astype(np.int8),
                np.where(is_dan, dan[keep], kc[keep]).astype(np.int64), float(t1),
                self.k[b], self.tk[b], self.dop[b], self.g[b], self.ip3[b], self.camp[b],
                self.er[b], self.alpha[b], self.beta[b], self.ts[b], comp.ptr, comp.target,
                comp.label, comp.dose, self.consts, *on,
            )  # fmt: skip
        if self.watch is not None:
            rows, col = self.watch
            self.samples.append(
                (t1, self.camp[:, rows, col].mean(1), self.er[:, rows, col].mean(1))
            )

    def apply(self) -> None:
        """Compose the event-ordered map on labelled strengths, then reset the map."""
        rows = self.comp.kc_row
        self.w[:] = np.where(self.comp.share > 0,
                             self.alpha[:, rows] * self.w + self.beta[:, rows], 1.0)
        np.clip(self.w, 0.0, self.consts[-1], out=self.w)  # bound the last rounding bit too
        self.alpha[:] = 1.0
        self.beta[:] = 0.0

    def saturated(self) -> int:
        """Labelled strengths within 1% of either bound, summed over replicates."""
        ceiling = self.consts[-1]
        return int((((self.w <= 0.01 * ceiling) | (self.w >= 0.99 * ceiling))
                    & (self.comp.share > 0)).sum())

    def copy(self) -> Rule:
        arrays = {k: v.copy() for k, v in vars(self).items() if isinstance(v, np.ndarray)}
        return replace(self, samples=list(self.samples), **arrays)


def rule_hash(rule: dict | None = None) -> str:
    """The constants' content hash, printed beside every run they enter."""
    return model_identity.digest(RULE if rule is None else rule)
