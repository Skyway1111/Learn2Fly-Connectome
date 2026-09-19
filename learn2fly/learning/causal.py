"""9R's M1 and M2: receptor-coupled causal induction, then a local protective or latent state."""

# The record is research/learning/causal-induction.md. A rule dict with a "form" key reaches
# this rule through `plasticity.Rule.new`; cuda/causal.cuh runs it in the kernel.

# file-length-ok: the constants, the numba event loop and the rule it advances are one

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

import numpy as np
from numba import njit, prange

from learn2fly.learning import learning, plasticity
from learn2fly.learning.plasticity import FLUSH, GL_N, GL_W, GL_X, Rule, _cleared, _touch

FORMS = ("level", "production")  # depression reads the cAMP level, or its coincident production
# Himmelreich 2017 Fig 3's functional EC50s, uM: dDA1 on Gs, DAMB on Gs and on Gq. DAMB's cAMP
# is about half dDA1's (Fig 1B), its share of G_s.
EC50_UM = {"ec50_1s": 0.61, "ec50_2s": 7.37, "ec50_2q": 0.0567}
DAMB_GS = 0.5
# uM per pulse unit: GRAB-DA1m's 130 nM (Sun 2018) at step 9's admissible sensor half-saturation,
# 0.05 to 10 pulse units (learning.SENSOR_K), and their geometric middle. Never fitted.
SENSOR_UM = 0.13
SCALES = {"saturated": 2.6, "middle": 0.183848, "linear": 0.013}  # 0.13 over 0.05, 0.707, 10
ELIGIBILITY_K = 3.0  # trace units: above one or two spikes, below step 7's admissible 4.5
# The constants a CausalRule reads, in its column order. 6, 7 and 8 keep plasticity's indices
# (the gains and the ceiling `Rule.apply` clips at); 0 is the KC trace's decay, as there.
KEYS = ("tau_k", "tau_d", "tau_i", "tau_a", "tau_e", "beta", "eta_a", "eta_e", "w_max", "km",
        "vmax", "scale", "ec50_1s", "ec50_2s", "ec50_2q", "damb_gs", "on_1", "on_2", "on_q",
        "elig_m", "elig_k", "level", "lam", "tau_p", "rho", "k_r", "tau_t", "theta")  # fmt: skip
# M2's keys, off in an M1 dict so its hash stays M1's: the protection's lam and tau_p, the
# latent's pull rho past trace k_r, its copy tag's tau_t and theta. Zero lam and rho are M1.
STATE = {"lam": 0.0, "tau_p": 1.0, "rho": 0.0, "k_r": 0.0, "tau_t": 60000.0, "theta": 0.1}
TAIL_EPS = 1e-16  # of the tail's own bound: what is left below this is dropped
TAIL_FLOOR = 1e-300


def spec(scale: str | float, elig_m: float, form: str = "level") -> dict:
    """An M1 variant's keys on top of `plasticity.RULE`: its scale, eligibility and form."""
    if form not in FORMS:
        msg = f"form {form!r} is not one of {FORMS}"
        raise ValueError(msg)
    s = SCALES[scale] if isinstance(scale, str) else float(scale)
    return {**plasticity.RULE, "form": form, "scale": s, **EC50_UM, "damb_gs": DAMB_GS,
            "elig_m": float(elig_m), "elig_k": ELIGIBILITY_K}  # fmt: skip


def consts(rule: dict, arm: str) -> tuple[float, ...]:
    """The constants under `arm`, an operation on a receptor or a coupling and never a gain."""
    on = {"on_1": float(arm != "dopr1"), "on_2": float(arm != "dopr2"), "on_q": float(arm != "gq")}
    got = {**STATE, **rule, **on, "level": float(rule["form"] == "level")}
    return tuple(float(got[key]) for key in KEYS)


def rests(rule: dict) -> dict[str, float]:
    """The tonic rest at gamma4's 31 tiling cells and at gamma1's and pedc's one cell."""
    # A network start writes the first everywhere and the second on its own columns.
    got = _rests(tuple(sorted(rule.items())))
    return {"g4": got[0], "g1": got[1], "pedc": got[1]}


@cache
def _rests(items: tuple) -> tuple[float, float]:
    rule = dict(items)
    return tuple(learning.OneKC(rule, cells).rest()[0] for cells in learning.TILINGS)


# The event loop. Every quantity the gains act on is a functional of the spike record alone, so
# the affine map per pair stays `plasticity.Rule`'s and `Rule.apply` composes it unchanged.


def collocation(nodes: int) -> np.ndarray:
    """(n, n) Gauss collocation: `a[j, m]`, the integral of node m's Lagrange basis to node j."""
    x = 0.5 * (1.0 + GL_X[GL_N.index(nodes), :nodes])
    out = np.zeros((5, 5))
    for m in range(nodes):
        basis = np.poly1d([1.0])
        for q in range(nodes):
            if q != m:
                basis *= np.poly1d([1.0, -x[q]]) / (x[m] - x[q])
        prim = basis.integ()
        out[:nodes, m] = prim(x) - prim(0.0)
    return out


COLLOCATION = np.stack([collocation(n) for n in GL_N])  # sightline-ok: 26 - a quadrature table


@njit(cache=True)
def _sensor(k: float, m: float, kh: float) -> float:
    """The cooperative calcium sensor S(k), 1 when absent (`m` 0)."""
    if m == 0.0:
        return 1.0
    if k <= 0.0:
        return 0.0
    x = (k / kh) ** m
    return x / (1.0 + x)


@njit(cache=True)
def _receptor(d: float, s: float, ec50: float) -> float:
    """A coupling's read of dopamine `d`: s d / (s d + EC50), or `d` itself at EC50 0."""
    if ec50 == 0.0:
        return d
    return s * d / (s * d + ec50)


@njit(cache=True)
def _couplings(d: float, cs: np.ndarray) -> tuple[float, float]:
    """(G_s, G_q) at dopamine `d` under the column's receptors and operations."""
    s = cs[11]
    gs = cs[16] * _receptor(d, s, cs[12]) + cs[15] * cs[17] * _receptor(d, s, cs[13])
    return gs, cs[17] * cs[18] * _receptor(d, s, cs[14])


@njit(cache=True)
def _tail(a0: float, k0: float, span: float, cs: np.ndarray) -> float:
    """int_0^span A E(k) ds with no dopamine: cAMP and the trace decaying from `a0` and `k0`."""
    ra, rk, m, kh = 1.0 / cs[3], 1.0 / cs[0], cs[19], cs[20]
    if a0 <= 0.0 or k0 <= 0.0 or span <= 0.0:
        return 0.0
    if m == 0.0:  # E(k) = k: closed form
        return a0 * k0 * -np.expm1(-span * (ra + rk)) / (ra + rk)
    h = 0.5 / ((m + 1.0) * rk + ra)  # the integrand's fastest decay, where E runs as k^(m+1)
    # E(k) falls at least as fast as k, so what is left past s is under the integrand over ra + rk
    first = a0 * k0 * _sensor(k0, m, kh) / (ra + rk)
    acc, a = 0.0, 0.0
    while a < span:
        b = min(a + h, span)
        hh = b - a
        for j in range(5):
            s = a + 0.5 * hh * (1.0 + GL_X[0, j])
            kk = k0 * np.exp(-s * rk)
            acc += 0.5 * hh * GL_W[0, j] * a0 * np.exp(-s * ra) * kk * _sensor(kk, m, kh)
        kk = k0 * np.exp(-b * rk)
        rest = a0 * np.exp(-b * ra) * kk * _sensor(kk, m, kh) / (ra + rk)
        if rest < TAIL_EPS * max(acc, first) or rest < TAIL_FLOOR:
            break
        a = b
    return acc


@njit(cache=True)
def _interval(  # noqa: PLR0913, PLR0915 - numba takes flat arrays
    i, c, dt, k0, cs, sus, dop, g, ip3, camp, er, alpha, beta, coin, touched, hits, n_hits, src,
    el, sn,
):  # fmt: skip
    """(i, c) over dt: D exact at every node, cAMP collocated; the depression it wrote."""
    # The cascade and the cAMP production are linear functionals of the couplings; the level
    # form reads cAMP at each node.
    tau_k, tau_d, tau_i, tau_a, tau_e = cs[0], cs[1], cs[2], cs[3], cs[4]
    beta_d, eta_a, km, vmax = cs[5], cs[6], cs[9], cs[10]
    m, kh, level = cs[19], cs[20], cs[21] != 0.0
    r, ra, rk = 1.0 / tau_i, 1.0 / tau_a, 1.0 / tau_k
    g0, cam = g[i, c], camp[i, c]
    acc = sg = si = 0.0
    a, d = 0.0, dop[i, c]
    if d > FLUSH:
        tau_low = km / vmax if km > 0.0 else tau_d
        h = 0.5 * min(tau_low, tau_i, tau_k, tau_a)
        while a < dt and d > FLUSH:
            b = min(a + h, dt)
            hh = b - a
            q = 0 if hh > 0.5 * h else 1 if hh > h / 16.0 else 2
            n = GL_N[q]
            for j in range(n):
                s = a + 0.5 * hh * (1.0 + GL_X[q, j])
                w = 0.5 * hh * GL_W[q, j]
                ds = _cleared(d, s - a, km, vmax) if km > 0.0 else d * np.exp(-(s - a) / tau_d)
                gs, gq = _couplings(ds, cs)
                kk = k0 * np.exp(-s * rk)
                e = kk * _sensor(kk, m, kh)
                src[j], el[j], sn[j] = gs * (e + beta_d), e, s
                back = dt - s
                e_i = np.exp(-back * r)
                sg += w * e_i * gq
                si += w * back * e_i * gq
                if not level:
                    acc += w * gs * e
            if level:  # cAMP at each node: the start's decayed, plus the collocated production
                for j in range(n):
                    x = 0.0
                    for mm in range(n):
                        x += COLLOCATION[q, j, mm] * src[mm] * np.exp(-(sn[j] - sn[mm]) * ra)
                    at = cam * np.exp(-(sn[j] - a) * ra) + hh * x
                    acc += 0.5 * hh * GL_W[q, j] * at * el[j]
            end = cam * np.exp(-hh * ra)
            for j in range(n):
                end += 0.5 * hh * GL_W[q, j] * np.exp(-(b - sn[j]) * ra) * src[j]
            cam = end
            d = _cleared(d, hh, km, vmax) if km > 0.0 else d * np.exp(-hh / tau_d)
            a = b
    if a < dt:  # no dopamine left: cAMP decays and, in the level form, still meets the trace
        if level:
            acc += _tail(cam, k0 * np.exp(-a * rk), dt - a, cs)
        cam *= np.exp(-(dt - a) * ra)
    a_i = np.exp(-dt * r)
    g[i, c] = g0 * a_i + r * sg
    ip3[i, c] = ip3[i, c] * a_i + g0 * r * dt * a_i + r * r * si
    camp[i, c] = cam
    dop[i, c] = d if d > FLUSH else 0.0
    er[i, c] *= np.exp(-dt / tau_e)
    coin[i, c] += acc
    x = eta_a * acc * sus
    f = np.exp(-x)
    if f != 1.0:
        _touch(i, c, touched, hits, n_hits)
    alpha[i, c] *= f
    beta[i, c] *= f
    return x


@njit(cache=True)
def _wrote(i, c, x, cs, prot, tag, latent, wp, alpha, beta) -> None:  # noqa: ANN001, PLR0913 - numba takes flat arrays
    """A write of exponent `x` raises the protection and the tag, and over theta the latent."""
    # The latent copies the strength the pair holds now, `alpha wp + beta` since the last apply.
    if cs[22] > 0.0:
        prot[i, c] += (1.0 - prot[i, c]) * -np.expm1(-cs[22] * x)
    tag[i, c] += x
    if cs[24] > 0.0 and tag[i, c] > cs[27]:
        latent[i, c] = alpha[i, c] * wp[i, c] + beta[i, c]


@njit(cache=True)
def _advance(  # noqa: PLR0913 - numba takes flat arrays
    i, c, t, k, tk, dop, g, ip3, camp, er, alpha, beta, ts, consts, prot, tag, latent, wp,
    touched, coin, hits, n_hits, src, el, sn,
):  # fmt: skip
    """(i, c) from its stamp to t: the protection and the tag decay on the pair's own clock."""
    dt = t - ts[i, c]
    if dt <= 0.0:
        return
    cs = consts[c]
    k0 = k[i] * np.exp(-(ts[i, c] - tk[i]) / cs[0])  # the trace at the interval's start
    ts[i, c] = t
    sus = 1.0 - prot[i, c]  # the interval's susceptibility, from its start
    if cs[22] > 0.0:
        prot[i, c] *= np.exp(-dt / cs[23])
    tag[i, c] *= np.exp(-dt / cs[26])
    if dop[i, c] == 0.0 and g[i, c] == 0.0 and ip3[i, c] == 0.0 and camp[i, c] == 0.0 \
            and er[i, c] == 0.0:  # fmt: skip
        return
    x = _interval(i, c, dt, k0, cs, sus, dop, g, ip3, camp, er, alpha, beta, coin, touched,
                  hits, n_hits, src, el, sn)  # fmt: skip
    _wrote(i, c, x, cs, prot, tag, latent, wp, alpha, beta)


@njit(cache=True)
def _observe(  # noqa: PLR0913 - numba takes flat arrays
    t, kind, row, t1, k, tk, dop, g, ip3, camp, er, alpha, beta, ts, ptr, target, label, dose,
    consts, prot, tag, latent, wp, sweep, touched, coin, reads, n_reads, hits, n_hits, lo, hi,
):  # fmt: skip
    """The launch's KC (kind 0) and DAN (kind 1) spikes in time order, then every pair to t1."""
    ncomp = dop.shape[1]
    log = reads.shape[0] > 0
    src, el, sn = np.empty(5), np.empty(5), np.empty(5)
    for q in range(t.size):
        if kind[q] == 0:  # a KC spike releases ER calcium in proportion to IP3 and the sensor
            i = row[q]
            if i < lo or i >= hi:
                continue
            kp = k[i] * np.exp(-(t[q] - tk[i]) / consts[0, 0]) + 1.0  # the trace it leaves
            for c in range(ncomp):
                _advance(i, c, t[q], k, tk, dop, g, ip3, camp, er, alpha, beta, ts, consts, prot,
                         tag, latent, wp, touched, coin, hits, n_hits, src, el,
                         sn)  # fmt: skip
                release = ip3[i, c] * _sensor(kp, consts[c, 19], consts[c, 20])
                if log:
                    m = n_reads[0]
                    n_reads[0] = m + 1
                    if m < reads.shape[0]:
                        reads[m, 0] = i * ncomp + c
                        reads[m, 1] = release
                        reads[m, 2] = coin[i, c]
                ee = consts[c, 7] * release * (1.0 - prot[i, c])
                if ee != 0.0:
                    _touch(i, c, touched, hits, n_hits)
                f = np.exp(-ee)
                alpha[i, c] *= f
                beta[i, c] = beta[i, c] * f + consts[c, 8] * -np.expm1(-ee)
                er[i, c] += release
                _wrote(i, c, ee, consts[c], prot, tag, latent, wp, alpha, beta)
                if consts[c, 24] > 0.0 and kp >= consts[c, 25] \
                        and alpha[i, c] * wp[i, c] + beta[i, c] != latent[i, c]:  # fmt: skip
                    r = np.exp(-consts[c, 24])  # a retrieving spike, where there is a gap
                    _touch(i, c, touched, hits, n_hits)
                    alpha[i, c] *= r
                    beta[i, c] = beta[i, c] * r + (1.0 - r) * latent[i, c]
            k[i], tk[i] = kp, t[q]
        else:  # a DAN spike doses each of its targets
            j = row[q]
            for e in range(ptr[j], ptr[j + 1]):
                i, c = target[e], label[e]
                if i < lo or i >= hi:
                    continue
                _advance(i, c, t[q], k, tk, dop, g, ip3, camp, er, alpha, beta, ts, consts, prot,
                         tag, latent, wp, touched, coin, hits, n_hits, src, el,
                         sn)  # fmt: skip
                dop[i, c] += dose[e]
    if not sweep:
        return
    for i in range(lo, hi):
        for c in range(ncomp):
            _advance(i, c, t1, k, tk, dop, g, ip3, camp, er, alpha, beta, ts, consts, prot,
                     tag, latent, wp, touched, coin, hits, n_hits, src, el, sn)  # fmt: skip


@njit(cache=True, parallel=True)
def _observe_all(  # noqa: PLR0913 - numba takes flat arrays
    ptr_b, t, kind, row, t1, k, tk, dop, g, ip3, camp, er, alpha, beta, ts, ptr, target, label,
    dose, consts, prot, tag, latent, wp, sweep, touched, coin, reads, n_reads, hits, n_hits,
    bounds, live,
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
            er[b], alpha[b], beta[b], ts[b], ptr, target, label, dose, consts, prot[b], tag[b],
            latent[b], wp[b], sweep, touched[b], coin[b], reads[job], n_reads[job], hits[b, q],
            n_hits[b, q], bounds[q], bounds[q + 1],
        )  # fmt: skip


@dataclass
class CausalRule(Rule):
    """`plasticity.Rule`'s state under 9R's event loop, and M2's state per pair beside it."""

    # (B, N, C) each pair's protection p, write tag and latent strength, the latent NaN until
    # the first launch copies the start into it
    prot: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    tag: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    latent: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    wp: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    _first: np.ndarray | None = field(default=None, repr=False, compare=False)

    @classmethod
    def blank(cls, comp: plasticity.Compartments, replicates: int, arm: str,
              consts: tuple[float, ...]) -> CausalRule:  # fmt: skip
        rule = super().blank(comp, replicates, arm, consts)
        n, c = comp.kcs.size, len(plasticity.COMPARTMENTS)
        rule.prot, rule.tag = np.zeros((replicates, n, c)), np.zeros((replicates, n, c))
        rule.latent = np.full((replicates, n, c), np.nan)
        rule.wp = np.zeros((replicates, n, c))
        return rule

    @property
    def m2(self) -> tuple[bool, bool]:
        """Whether the protection and the latent are on."""
        return tuple(bool((self.by_col[:, KEYS.index(key)] > 0).any()) for key in ("lam", "rho"))

    @property
    def frozen(self) -> bool:
        """Zero gains freeze strengths only when no live column can retrieve a different latent."""
        if not self.live.any():
            return True
        if not super().frozen:
            return False
        retrieves = self.by_col[:, KEYS.index("rho")] > 0
        if not retrieves.any():
            return True
        initialized = ~np.isnan(self.latent) & retrieves & self.live[:, None, None]
        return not initialized.any() or not ((self.latent != self.pairs()) & initialized).any()

    @property
    def states(self) -> int:
        """Rule's dynamical states, the causal cAMP per pair, and M2's state where it is on."""
        n, c = self.dop.shape[1:]
        return super().states + n * c * (1 + sum(self.m2))

    @property
    def nbytes(self) -> int:
        """Rule's bytes per replicate, and M2's arrays beside them."""
        extra = sum(getattr(self, k).nbytes for k in ("prot", "tag", "latent", "wp"))
        return super().nbytes + extra // self.w.shape[0]

    def first(self) -> np.ndarray:
        """(N, C) each pair's first labelled edge, -1 where the KC row has none in the column."""
        # A pair's labelled edges start at one value and take one map, so they hold one value.
        if self._first is None:
            ptr, idx = self.edges_of()
            first = np.full((self.comp.kcs.size, len(plasticity.COMPARTMENTS)), -1, np.int64)
            for c in range(first.shape[1]):
                labelled = idx[self.comp.share[idx, c] > 0]
                rows = self.comp.kc_row[labelled]
                keep = np.r_[True, rows[1:] != rows[:-1]][: rows.size]  # each row's first
                first[rows[keep], c] = labelled[keep]
            self._first = first
        return self._first

    def pairs(self) -> np.ndarray:
        """(B, N, C) each pair's strength, NaN where the KC row has no synapse in the column."""
        first = self.first()
        got = self.w[:, np.maximum(first, 0), np.arange(first.shape[1])]
        return np.where(first >= 0, got, np.nan)

    def tile(self, branches: int) -> CausalRule:
        got = super().tile(branches)
        got._first = self._first  # per KC row, not per replicate
        return got

    def observe(self, spikes: list, t1: float, *, sweep: bool = True, reads: bool = False) -> None:
        if self.m2[1]:  # the latent's strengths, read only where a column retrieves
            self.wp = self.pairs()  # the start is the first latent, in place: a view holds it
            np.copyto(self.latent, self.wp, where=np.isnan(self.latent))
        super().observe(spikes, t1, sweep=sweep, reads=reads)

    @property
    def gated(self) -> bool:
        return False

    def loop(  # noqa: PLR0913 - the sorted events and the event loop's outputs
        self, ptr_b: np.ndarray, t: np.ndarray, kind: np.ndarray, row: np.ndarray, t1: float,
        log: np.ndarray, n_reads: np.ndarray, bounds: np.ndarray, *, sweep: bool,
    ) -> None:  # fmt: skip
        comp = self.comp
        _observe_all(
            ptr_b, t, kind, row, t1, self.k, self.tk, self.dop, self.g, self.ip3, self.camp,
            self.er, self.alpha, self.beta, self.ts, comp.ptr, comp.target, comp.label,
            comp.dose, self.by_col, self.prot, self.tag, self.latent, self.wp, sweep, self.touched,
            self.coin, log, n_reads, self.hits, self.n_hits, bounds, self.live,
        )  # fmt: skip

    def device_view(self) -> plasticity.DeviceView:
        """cuda/causal.cuh's view: the constants by column, M2's state, the first edges."""
        if self.m2[1]:
            np.copyto(self.latent, self.pairs(), where=np.isnan(self.latent))
        if self._view is None:
            m2 = {name: getattr(self, name) for name in plasticity.M2_STATE}
            # the production form without a sensor has a KC trace its groups can factor out
            cols = self.by_col
            factored = (
                not cols[:, KEYS.index("level")].any() and not cols[:, KEYS.index("elig_m")].any()
            )
            self._view = self._maps(cols, m2, COLLOCATION, self.first().astype(np.int32),
                                    factored=factored)  # fmt: skip
        return self._view
