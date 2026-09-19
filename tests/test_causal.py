"""9R's M1: the linear limit is M0, the level form matches a fine integration, the operations."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from learn2fly.core import lif
from learn2fly.learning import causal, learning, plasticity
from learn2fly.learning.learning import OneKC

FAST = {**learning.STEP3, "tau_k": learning.SCAN_K, **learning.clearance(100.0),
        "eta_a": 5.469857741887107e-05, "eta_e": 0.03813045670235644}  # fmt: skip
LEAD = 7000.0
ETA_A = {"level": 1.5e-8, "production": 2e-4}  # each form's depression near a third of a log unit


def m1(form: str, elig_m: float, scale: str = "middle") -> dict:
    return {**causal.spec(scale, elig_m, form), **{k: FAST[k] for k in ("tau_k", "km", "vmax")},
            "eta_a": ETA_A[form], "eta_e": 0.05}  # fmt: skip


def events(toy: OneKC, isi: float) -> list[tuple[float, int]]:
    return sorted(toy.cue(LEAD, learning.HANDLER) + toy.pulses(LEAD + isi, learning.HANDLER))


def test_the_linear_limit_is_m0() -> None:
    """Linear reads, no sensor, the production form and eta_a over G_s's 1.5: M0's strengths."""
    linear = {
        **FAST,
        **causal.spec(1.0, 0.0, "production"),
        **{k: FAST[k] for k in FAST},
        "ec50_1s": 0.0,
        "ec50_2s": 0.0,
        "ec50_2q": 0.0,
        "eta_a": FAST["eta_a"] / 1.5,
    }
    for isi in learning.ISIS:
        want = OneKC(FAST).strength(isi, w0=1.0)
        got = OneKC(linear).strength(isi, w0=1.0)
        assert got == pytest.approx(want, rel=1e-12)


def reference(rule: dict, record: list[tuple[float, int]], end: float, w0: float,
              dans: int) -> float:  # fmt: skip
    """The same pair by an adaptive integrator between events: D, G, I, cAMP and the strength."""
    cs = np.array(causal.consts(rule, "wt"))
    tau_k, tau_i, tau_a, beta, eta_a, eta_e, w_max = cs[[0, 2, 3, 5, 6, 7, 8]]
    km, vmax, m, kh, level = cs[9], cs[10], cs[19], cs[20], cs[21]
    dose = 1.0 / (dans * learning.PULSE_SPIKES)

    def sensor(k: float) -> float:
        return 1.0 if m == 0 else (k / kh) ** m / (1 + (k / kh) ** m)

    def couplings(d: float) -> tuple[float, float]:
        s = cs[11]
        r = lambda ec: s * d / (s * d + ec)  # noqa: E731 - a local alias
        return r(cs[12]) + cs[15] * r(cs[13]), r(cs[14])

    state, t, k, tk = np.array([0.0, 0.0, 0.0, 0.0, w0]), 0.0, 0.0, -1e9
    for at, cell in [*record, (end, -1)]:
        k_at = k * np.exp(-(t - tk) / tau_k)

        def rhs(s: float, y: np.ndarray, k0: float = k_at, t0: float = t) -> list[float]:
            d, g, i, a, w = y
            kk = k0 * np.exp(-(s - t0) / tau_k)
            gs, gq = couplings(max(d, 0.0))
            e = kk * sensor(kk)
            return [-vmax * d / (km + d), (gq - g) / tau_i, (g - i) / tau_i,
                    gs * (e + beta) - a / tau_a, -eta_a * (a if level else gs) * e * w]  # fmt: skip

        if at > t:
            state = solve_ivp(rhs, (t, at), state, method="DOP853", rtol=1e-12,
                              atol=1e-15).y[:, -1]  # fmt: skip
        t = at
        if cell == 0:  # a KC spike releases I S(k+), then the trace jumps
            k = k * np.exp(-(t - tk) / tau_k) + 1.0
            tk = t
            f = np.exp(-eta_e * state[2] * sensor(k))
            state[4] = state[4] * f + w_max * (1 - f)
        elif cell > 0:
            state[0] += dose
    return float(state[4])


@pytest.mark.parametrize(("form", "elig_m"), [("level", 3.0), ("level", 0.0), ("production", 3.0)])
@pytest.mark.parametrize("isi", [500.0, -1200.0])
def test_the_event_loop_matches_a_fine_integration(form: str, elig_m: float, isi: float) -> None:
    """Handler's two pinned pairings on one KC and two DAN cells, strength after 10 s."""
    rule = m1(form, elig_m)
    toy = OneKC(rule, 2)
    record = events(toy, isi)
    end = LEAD + 10000.0
    got = toy.run(record, [end], w0=1.0)[0, 0]
    assert got == pytest.approx(reference(rule, record, end, 1.0, 2), rel=1e-7)


@pytest.mark.parametrize("form", causal.FORMS)
@pytest.mark.parametrize("elig_m", [0.0, 3.0])
def test_a_single_input_writes_nothing(form: str, elig_m: float) -> None:
    """Dopamine alone and KC spikes alone leave the strength exactly where it started."""
    toy = OneKC(m1(form, elig_m))
    alone = {"dopamine": toy.pulses(LEAD, learning.HANDLER), "KC": toy.cue(LEAD, learning.HANDLER)}
    for name, record in alone.items():
        assert toy.run(record, [LEAD + 20000.0], w0=2.0)[0, 0] == 2.0, name


def test_the_operations_act_on_receptors_and_couplings() -> None:
    """DopR2 null and Gq inhibited both stop IP3; only the null also removes DAMB's cAMP."""
    toy = OneKC(m1("level", 0.0), 2)
    record = events(toy, 500.0)
    got = {}
    for arm in plasticity.ARMS:
        toy.run(record, [LEAD + 3000.0], w0=1.0, arm=arm)
        got[arm] = (float(toy.last.camp.max()), float(toy.last.ip3.max()))
    assert got["dopr2"][1] == got["gq"][1] == 0.0
    assert got["wt"][1] == got["dopr1"][1] > 0.0
    assert got["dopr2"][0] < got["gq"][0] == got["wt"][0]
    assert 0.0 < got["dopr1"][0] < got["dopr2"][0]


def test_the_rule_forks_its_state_and_hands_the_device_its_columns() -> None:
    """A dict with a form builds a CausalRule, whose M2 state forks and copies with it."""
    rule = plasticity.Rule.new(learning.one_kc(2, learning.PULSE_SPIKES), 3, "wt", m1("level", 3))
    assert isinstance(rule, causal.CausalRule)
    assert rule.prot.shape == (3, 1, len(plasticity.COMPARTMENTS))
    assert rule.tile(2).prot.shape == (6, 1, len(plasticity.COMPARTMENTS))
    copy = rule.copy()
    copy.prot[:] = 0.5
    assert (rule.prot == 0.0).all()
    view = rule.device_view()
    assert view.consts.shape == (len(plasticity.COMPARTMENTS), len(causal.KEYS))
    assert view.state["prot"] is rule.prot  # the kernel writes back into the rule's own arrays


def test_a_zero_gain_rule_is_frozen_and_a_retrieving_one_moves_nothing_without_writes() -> None:
    """Both gains zero: `frozen`, and even M2's retrieval leaves every strength where it started."""
    rule = fresh({**m1("production", 0.0), "eta_a": 0.0, "eta_e": 0.0, "rho": 0.1, "k_r": 1.0})
    assert rule.frozen
    toy = OneKC(m1("production", 0.0), 2)
    feed(rule, events(toy, 500.0), LEAD + 10000.0)
    assert (rule.w == plasticity.W_START).all()
    assert not fresh(m1("production", 0.0)).frozen


def test_zero_gains_still_allow_retrieval_of_a_different_latent() -> None:
    rule = fresh({**m1("production", 0.0), "eta_a": 0.0, "eta_e": 0.0,
                  "rho": np.log(2), "k_r": 1.0})
    col = plasticity.COMPARTMENTS.index("g4")
    rule.w[:] = 2.0
    rule.latent[0, 0, col] = 1.0
    assert not rule.frozen
    feed(rule, [(1.0, 0)], 2.0)
    assert rule.w[0, 0, col] == 1.5


def fresh(rule: dict) -> plasticity.Rule:
    return plasticity.Rule.new(learning.one_kc(2, learning.PULSE_SPIKES), 1, "wt", rule)


def test_per_compartment_retrieval_initializes_its_latent_and_updates_the_device_view() -> None:
    spec = m1("production", 0.0)
    rule = fresh(spec)
    rule.device_view()
    rule.per_compartment({"g4": {**spec, "rho": np.log(2), "k_r": 1.0}})
    col = plasticity.COMPARTMENTS.index("g4")
    assert rule.device_view().consts[col, causal.KEYS.index("rho")] == np.log(2)
    feed(rule, [(1.0, 0)], 2.0)
    assert rule.w[0, 0, col] == plasticity.W_START


def test_a_rule_without_doses_has_a_device_view() -> None:
    comp = learning.one_kc(2, learning.PULSE_SPIKES)
    comp = comp._replace(ptr=np.zeros_like(comp.ptr), target=comp.target[:0],
                         label=comp.label[:0], dose=comp.dose[:0])
    assert plasticity.Rule.new(comp, 1).device_view().groups[4].size == 0


def feed(rule: plasticity.Rule, record: list[tuple[float, int]], end: float) -> None:
    """One launch of `record` on the rule's one KC and two DAN cells, then the apply."""
    spikes = lif.Spikes(np.array([t for t, _ in record], float),
                                   np.array([j for _, j in record], np.int32), 3)  # fmt: skip
    rule.observe([spikes], end)
    rule.apply()


def test_protection_scales_the_next_write_and_decays_on_the_pair_clock() -> None:
    """A second identical pairing writes (1 - p) of the first's exponent; p then decays."""
    rule = fresh({**m1("production", 0.0), "lam": 0.5, "tau_p": 60000.0})
    toy = OneKC(rule, 2)
    col = toy.col
    first = events(toy, 500.0)
    feed(rule, first, LEAD + 10000.0)
    p = float(rule.prot[0, 0, col])
    one = -np.log(rule.w[0, 0, col])
    assert 0.0 < p < 1.0
    second = [(t + 20000.0, j) for t, j in first]
    w0 = rule.w[0, 0, col]
    feed(rule, second, LEAD + 30000.0)
    assert -np.log(rule.w[0, 0, col] / w0) < one
    feed(rule, [], LEAD + 30000.0 + 5 * 60000.0)
    assert rule.prot[0, 0, col] < 0.01 * p * np.exp(5)


def test_the_latent_copies_a_pairing_ignores_a_read_and_a_cue_restores_half() -> None:
    """Over theta the latent tracks the strength; a later erasure is half undone by one read."""
    rule = fresh({**m1("production", 0.0), "rho": np.log(2) / 15, "k_r": 5.0})
    toy = OneKC(rule, 2)
    col = toy.col
    feed(rule, events(toy, 500.0), LEAD + 10000.0)
    stored = rule.w[0, 0, col]
    assert stored < 1.0
    assert rule.latent[0, 0, col] == pytest.approx(stored, rel=1e-12)
    rule.w[:] = 2.0  # an erasure the rule did not write, far from the latent
    rule.refresh()
    later = LEAD + 20.0 * 60000.0
    feed(rule, [(later + t, 0) for t in np.arange(0.0, 1000.0, 50.0)], later + 2000.0)
    assert rule.latent[0, 0, col] == pytest.approx(stored, rel=1e-12)
    assert rule.w[0, 0, col] == pytest.approx(stored + 0.5 * (2.0 - stored), rel=1e-9)
