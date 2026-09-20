"""The timing rule: closed forms, event order, receptor arms, launch splits, the session's copy."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from learn2fly.core import lif, parallel, session
from learn2fly.learning import conditioning, plasticity
from learn2fly.learning.plasticity import Compartments, Rule
from tests.test_lif import DELIVERED, FORCE_EVERY_STEP, P

if TYPE_CHECKING:
    from collections.abc import Callable

    from learn2fly.core import connectome

C = len(plasticity.COMPARTMENTS)
G4, G5 = plasticity.COMPARTMENTS.index("g4"), plasticity.COMPARTMENTS.index("g5")
TEST_RULE = {"tau_k": 400.0, "tau_d": 900.0, "tau_i": 700.0, "eta_a": 0.003, "eta_e": 0.005,
             "tau_a": 300.0, "tau_e": 500.0, "beta": 0.2, "w_max": 8.0}  # fmt: skip
EQUAL = {**TEST_RULE, "tau_i": 900.0}  # the cascade at the dopamine's constant: the limit forms
# Step 4's transduction: saturable clearance, the read on top of it, and the read alone
SATURABLE = {**TEST_RULE, "km": 0.2, "vmax": 0.002}
GATED = {**SATURABLE, "n_hill": 2.0, "k_hill": 0.5}
GATED_LINEAR = {**TEST_RULE, "n_hill": 3.0, "k_hill": 1.0}
TRANSDUCED = (SATURABLE, GATED, GATED_LINEAR)
QUADRATURE = 1e-9  # the transduction path's tolerance against the oracle and across splits
G4_SHARE = np.eye(C)[G4]  # an edge with every synapse in g4


def toy(share: np.ndarray = G4_SHARE, dose: float = 1.0, n: int = 3) -> Compartments:
    """Neuron 0 a KC on edge 0 with `share`, neuron 1 a DAN dosing (KC 0, c) where share > 0."""
    cols = np.flatnonzero(share).astype(np.int64)
    kc_of, dan_of = np.full(n, -1, np.int32), np.full(n, -1, np.int32)
    kc_of[0], dan_of[1] = 0, 0
    return Compartments(
        np.array([0]), np.array([0]), np.array([0]), share[None, :], np.array([1]),
        np.array([0, cols.size]), np.zeros(cols.size, np.int64), cols, np.full(cols.size, dose),
        kc_of, dan_of,
    )  # fmt: skip


def spikes(events: list[tuple[float, int]], n: int = 3) -> lif.Spikes:
    t = np.array([t for t, _ in events], float)
    return lif.Spikes(t, np.array([i for _, i in events], np.int32), n)


@pytest.mark.parametrize("causal", [False, True])
def test_fork_byte_account_counts_the_arrays_actually_copied(causal):
    from tests.test_causal import m1

    rule = Rule.new(toy(), 3, rule=m1("level", 3) if causal else TEST_RULE)
    if causal:
        rule.first()
    else:
        _ = rule.by_col
    tiled = rule.tile(2)
    copied = sum(v.nbytes for k, v in vars(tiled).items() if isinstance(v, np.ndarray)
                 and not np.shares_memory(v, getattr(rule, k)))
    assert rule.fork_nbytes == copied // 2


def observed(events: list[tuple[float, int]], t1: float, arm: str = "wt", rule: dict | None = None,
             splits: tuple[float, ...] = ()) -> Rule:  # fmt: skip
    """One replicate through the rule, the record cut at `splits`, `apply` after each piece."""
    r = Rule.new(toy(), 1, arm, rule or TEST_RULE)
    s = spikes(events)
    for a, b in zip((-np.inf, *splits), (*splits, t1), strict=True):
        r.observe([replace(s, t_ms=s.t_ms[(s.t_ms >= a) & (s.t_ms < b)],
                           neuron=s.neuron[(s.t_ms >= a) & (s.t_ms < b)])], b)  # fmt: skip
        r.apply()
    return r


def integrated(events: list[tuple[float, int]], t1: float, rule: dict) -> dict[str, float]:
    """The same equations by scipy between events, the jumps by hand: one (KC, compartment)."""
    names = ("tau_k", "tau_d", "tau_i", "tau_a", "tau_e", "beta")
    tau_k, tau_d, tau_i, tau_a, tau_e, beta = (rule[k] for k in names)
    km, vmax, n, kh = (rule.get(k, 0.0) for k in plasticity.TRANSDUCTION)

    def rhs(_: float, y: np.ndarray) -> list[float]:
        k, d, g, i, a, e, w = y
        x = d if n == 0 else d**n / (kh**n + d**n)  # the read, D itself or the Hill form
        dd = -vmax * d / (km + d) if km > 0 else -d / tau_d
        return [-k / tau_k, dd, (x - g) / tau_i, (g - i) / tau_i,
                -a / tau_a + k * x + beta * x, -e / tau_e, -rule["eta_a"] * k * x * w]  # fmt: skip

    y, t, pot = np.zeros(7), events[0][0], 0.0
    y[-1] = 1.0
    for t_next, cell in [*events, (t1, -1)]:
        if t_next > t:
            y = solve_ivp(rhs, (t, t_next), y, method="DOP853", rtol=1e-12, atol=1e-15).y[:, -1]
        t = t_next
        if cell == 1:
            y[1] += 1.0
        elif cell == 0:
            pot += y[3]
            y[-1] = rule["w_max"] - (rule["w_max"] - y[-1]) * np.exp(-rule["eta_e"] * y[3])
            y[5] += y[3]
            y[0] += 1.0
    return dict(zip(("k", "dop", "g", "ip3", "camp", "er", "w"), y, strict=True)) | {"pot": pot}


def state(r: Rule, t1: float) -> dict[str, float]:
    k = float(r.k[0, 0] * np.exp(-(t1 - r.tk[0, 0]) / r.consts[0]))
    return {"k": k, **{name: float(getattr(r, name)[0, 0, G4])
                       for name in ("dop", "g", "ip3", "camp", "er")}}  # fmt: skip


@pytest.mark.parametrize("rule", [TEST_RULE, EQUAL, *TRANSDUCED])
def test_the_event_loop_matches_scipy_on_a_two_spike_train(rule: dict) -> None:
    events = [(100.0, 1), (350.0, 0), (600.0, 1), (700.0, 0), (700.0, 1)]
    r = observed(events, 1500.0, rule=rule)
    want = integrated(events, 1500.0, rule)
    got = state(r, 1500.0)
    for name, value in got.items():
        assert abs(value - want[name]) < QUADRATURE, name
    assert abs(r.w[0, 0, G4] - want["w"]) < QUADRATURE
    assert r.alpha[0, 0, G4] == 1.0 and r.beta[0, 0, G4] == 0.0
    assert r.states == 1 + 3 * C + 1


@pytest.mark.parametrize("rule", TRANSDUCED)
def test_a_spent_trace_flushes_and_the_long_interval_matches_scipy(rule: dict) -> None:
    # A dose, a KC spike inside the transient, then a 25 s gap: the trace flushes to zero on
    # the way and the cascade decays on the closed forms; the read after the gap agrees.
    events = [(100.0, 1), (300.0, 0), (25000.0, 0), (25100.0, 1)]
    r = observed(events, 26000.0, rule=rule)
    want = integrated(events, 26000.0, rule)
    for name, value in state(r, 26000.0).items():
        assert abs(value - want[name]) < QUADRATURE, name
    assert abs(r.w[0, 0, G4] - want["w"]) < QUADRATURE
    assert r.w[0, 0, G4] != 1.0
    spent = observed(events[:2], 25000.0, rule=rule)
    assert spent.dop[0, 0, G4] == 0.0  # below FLUSH the trace reads exactly zero


@pytest.mark.parametrize("d0", [1e-9, 0.01, 0.2, 1.0, 4.3, 300.0])
@pytest.mark.parametrize("dt", [0.01, 36.0, 1899.03, 1e5])
def test_the_saturable_decay_solves_its_implicit_equation(d0: float, dt: float) -> None:
    km, vmax = 0.152, 0.00152
    cleared = plasticity._cleared
    d = cleared(d0, dt, km, vmax)
    assert 0.0 <= d <= d0
    if d > 1e-200:  # the implicit equation, conditioned by (d0 + km) / vmax in time
        implied = (d0 - d + km * np.log(d0 / d)) / vmax
        assert abs(implied - dt) < 1e-12 * dt + 1e-14 * (d0 + km) / vmax
    chained = cleared(cleared(d0, dt / 3, km, vmax), 2 * dt / 3, km, vmax)
    assert abs(chained - d) <= 1e-13 * d + 1e-300


def test_order_decides_which_drive_moves() -> None:
    tau_k, tau_d = TEST_RULE["tau_k"], TEST_RULE["tau_d"]
    tau_kd = 1 / (1 / tau_k + 1 / tau_d)
    # KC first: no IP3 was there to read, so only the coincidence integral over the DAN's tail
    r = observed([(100.0, 0), (300.0, 1)], 1000.0)
    assert r.w[0, 0, G4] < 1
    acc = np.exp(-200 / tau_k) * tau_kd * (1 - np.exp(-700 / tau_kd))
    assert abs(r.w[0, 0, G4] - np.exp(-TEST_RULE["eta_a"] * acc)) < 1e-12
    # DAN first: the KC spike reads the IP3 the dose made, and the integral runs on D's tail
    r = observed([(100.0, 1), (300.0, 0)], 1000.0)
    acc = np.exp(-200 / tau_d) * tau_kd * (1 - np.exp(-700 / tau_kd))
    pot = integrated([(100.0, 1), (300.0, 0)], 1000.0, TEST_RULE)["pot"]
    assert pot > 0
    assert (
        abs(
            r.w[0, 0, G4]
            - (8 - 7 * np.exp(-TEST_RULE["eta_e"] * pot)) * np.exp(-TEST_RULE["eta_a"] * acc)
        )
        < 1e-9
    )
    # no DAN: every trace but k stays exactly 0, and strengths stay at one
    r = observed([(100.0, 0), (400.0, 0)], 1000.0)
    assert (r.w == 1.0).all()
    assert all(getattr(r, name).sum() == 0.0 for name in ("dop", "g", "ip3", "camp", "er"))


@pytest.mark.parametrize("rule", [TEST_RULE, *TRANSDUCED])
def test_the_same_record_through_any_launch_split_is_one_state(rule: dict) -> None:
    events = [(100.0, 1), (350.0, 0), (600.0, 1), (700.0, 0)]
    whole = observed(events, 1500.0, rule=rule)
    tolerance = 1e-12 if rule is TEST_RULE else QUADRATURE  # closed form, or the quadrature's
    for splits in ((350.0,), (600.0,), (123.4, 350.0, 600.0, 1400.0)):
        split = observed(events, 1500.0, rule=rule, splits=splits)
        for name in ("w", "k", "dop", "g", "ip3", "camp", "er"):
            np.testing.assert_allclose(getattr(split, name), getattr(whole, name), rtol=0,
                                       atol=tolerance, err_msg=name)  # fmt: skip


@pytest.mark.parametrize("rule", TRANSDUCED)
def test_two_millisecond_launches_reproduce_the_whole_record(rule: dict) -> None:
    # The sweep at every fine launch takes the two-node quadrature; 750 splits agree with one.
    events = [(100.0, 1), (350.0, 0), (600.0, 1), (700.0, 0)]
    whole = observed(events, 1500.0, rule=rule)
    fine = observed(events, 1500.0, rule=rule, splits=tuple(np.arange(2.0, 1500.0, 2.0)))
    for name in ("w", "k", "dop", "g", "ip3", "camp", "er"):
        np.testing.assert_allclose(getattr(fine, name), getattr(whole, name), rtol=0,
                                   atol=QUADRATURE, err_msg=name)  # fmt: skip


@pytest.mark.parametrize("rule", [TEST_RULE, SATURABLE])
def test_a_lazy_sweep_defers_an_event_less_pair_and_composes_it_exactly(rule: dict) -> None:
    # The first launch sweeps; one ending 10 ms later without an event leaves the pair at its
    # stamp and its strength lagging; a launch SWEEP_MS on sweeps by itself and composes all.
    events = [(50.0, 0), (100.0, 1), (700.0, 0)]
    cuts = (110.0, 120.0, 900.0)
    eager = observed(events, 1500.0, rule=rule, splits=cuts)
    lazy = Rule.new(toy(), 1, rule=rule)
    s = spikes(events)
    for a, b in zip((-np.inf, *cuts), (*cuts, 1500.0), strict=True):
        piece = replace(s, t_ms=s.t_ms[(s.t_ms >= a) & (s.t_ms < b)],
                        neuron=s.neuron[(s.t_ms >= a) & (s.t_ms < b)])  # fmt: skip
        lazy.observe([piece], b, sweep=b == 1500.0)
        if b == 120.0:  # ten ms after the sweep at 110 and no event: nothing composed yet
            assert lazy.alpha[0, 0, G4] == 1.0
            assert lazy.ts[0, 0, G4] == 110.0
        if b == 900.0:  # 790 ms after the sweep at 110, the launch swept on its own
            assert lazy.swept == 900.0
        lazy.apply()
        if b == 120.0:
            lagging = lazy.w[0, 0, G4]
    assert observed(events, 120.0, rule=rule, splits=(110.0,)).w[0, 0, G4] < lagging
    tolerance = 1e-12 if rule is TEST_RULE else QUADRATURE
    for name in ("w", "k", "dop", "g", "ip3", "camp", "er", "ts"):
        np.testing.assert_allclose(getattr(lazy, name), getattr(eager, name), rtol=0,
                                   atol=tolerance, err_msg=name)  # fmt: skip


@pytest.mark.parametrize("rule", [TEST_RULE, SATURABLE])
def test_replicates_observed_together_match_each_alone(rule: dict) -> None:
    # Three replicates with different records through one parallel observe, against each
    # replicate on its own rule; the records differ in length and one is empty.
    records = ([(100.0, 1), (350.0, 0), (700.0, 0)],
               [(50.0, 0), (60.0, 1), (900.0, 1), (950.0, 0)], [])  # fmt: skip
    together = Rule.new(toy(), 3, rule=rule)
    together.observe([spikes(e) for e in records], 1500.0)
    together.apply()
    for b, events in enumerate(records):
        alone = observed(events, 1500.0, rule=rule) if events else Rule.new(toy(), 1, rule=rule)
        if not events:
            alone.observe([spikes([])], 1500.0)
            alone.apply()
        for name in ("w", "k", "dop", "g", "ip3", "camp", "er", "tk", "ts"):
            np.testing.assert_array_equal(getattr(together, name)[b], getattr(alone, name)[0],
                                          err_msg=f"{name} replicate {b}")  # fmt: skip


@pytest.mark.parametrize("rule", [TEST_RULE, *TRANSDUCED])
def test_each_receptor_arm_deletes_its_branch_and_nothing_else(rule: dict) -> None:
    events = [(100.0, 1), (350.0, 0), (600.0, 1), (700.0, 0)]
    wt = observed(events, 1500.0, rule=rule)
    dopr1 = observed(events, 1500.0, arm="dopr1", rule=rule)
    assert dopr1.camp.sum() == 0.0  # no cAMP, no depression: the potentiation alone
    assert dopr1.w[0, 0, G4] > 1
    for name in ("k", "dop", "g", "ip3", "er"):
        np.testing.assert_array_equal(getattr(dopr1, name), getattr(wt, name), err_msg=name)
    for arm in ("dopr2", "gq"):
        off = observed(events, 1500.0, arm=arm, rule=rule)
        assert off.g.sum() == off.ip3.sum() == off.er.sum() == 0.0
        assert off.w[0, 0, G4] < 1  # the coincidence branch alone: depression under both orders
        for name in ("k", "dop", "camp"):
            np.testing.assert_array_equal(getattr(off, name), getattr(wt, name), err_msg=name)
    pot = integrated(events, 1500.0, rule)["pot"]
    assert abs(dopr1.w[0, 0, G4] - (8 - 7 * np.exp(-rule["eta_e"] * pot))) < QUADRATURE
    assert abs(wt.w[0, 0, G4] - integrated(events, 1500.0, rule)["w"]) < QUADRATURE


def test_a_gamma5_pulse_reaches_mbon05_through_its_g5_synapses_alone(
    full: connectome.Connectome,
) -> None:
    circ = conditioning.circuit(full)
    comp = plasticity.compartments(full, circ)
    n = circ.sub.neurons
    assert set(n.type.iloc[comp.dans]) >= {"PAM08", "PAM07", "PAM01", "PPL101", "PAM11"}
    assert np.isin(circ.dans, comp.dans).all()
    # the uniform dose: every right gamma-4 DAN once is one unit on each right KC with g4
    side = n.somaSide.to_numpy()[comp.kcs]
    dose = np.zeros((comp.kcs.size, C))
    for j in circ.dans:  # the frozen set: the right-projecting PAM08 and PAM07 cells
        row = comp.dan_of[j]
        e = slice(comp.ptr[row], comp.ptr[row + 1])
        np.add.at(dose, (comp.target[e], comp.label[e]), comp.dose[e])
    on = dose[:, G4] > 0
    assert (side[on] == "R").all()
    np.testing.assert_allclose(dose[on, G4], 1.0, atol=1e-12)
    assert dose[:, [c for c in range(C) if c != G4]].sum() == 0.0
    # a right PAM01 spike, then every KC once: only edges with a g5 synapse move
    pam01 = [int(j) for j in circ.sub.select(["PAM01"]) if comp.dan_of[j] >= 0
             and side[comp.target[comp.ptr[comp.dan_of[j]]]] == "R"]  # fmt: skip
    rule = Rule.new(comp, 1, rule=TEST_RULE)
    rule.observe([spikes([(0.0, pam01[0]), *((500.0, int(i)) for i in comp.kcs)], circ.sub.n)],
                 1000.0)  # fmt: skip
    assert (rule.dop[0, :, [c for c in range(C) if c != G5]] == 0).all()
    assert rule.dop[0, :, G5].max() > 0
    rule.apply()
    moved, right = rule.w[0, :, G5] != 1, side[comp.kc_row] == "R"
    assert moved.any()
    assert (rule.w[0, :, np.arange(C) != G5] == 1).all()
    assert (comp.share[moved, G5] > 0).all()
    assert right[moved].all()
    assert (comp.share[~moved & right, G5] == 0).all()
    table = circ.plastic
    assert rule.states == comp.kcs.size * (1 + 3 * C) + int(
        (table[list(plasticity.COMPARTMENTS)] > 0).to_numpy().sum()
    )
    primary = table.post.to_numpy() == circ.outputs["MBON05"]
    assert table.g5[moved & primary].sum() == table.g5[primary].sum() > 0
    assert table.g5[primary].sum() / table.synapses[primary].sum() < 0.05  # the g5 border share


def test_anatomical_dose_sums_to_one_full_pulse_on_average(full: connectome.Connectome) -> None:
    circ = conditioning.circuit(full)
    comp = plasticity.compartments(full, circ, dose="anatomical")
    n = circ.sub.neurons
    side = n.somaSide.to_numpy()[comp.kcs]
    dose = np.zeros((comp.kcs.size, C))
    for j in circ.dans:
        row = comp.dan_of[j]
        e = slice(comp.ptr[row], comp.ptr[row + 1])
        np.add.at(dose, (comp.target[e], comp.label[e]), comp.dose[e])
    uniform = plasticity.compartments(full, circ)
    targets = np.zeros(comp.kcs.size, bool)
    for j in circ.dans:
        row = uniform.dan_of[j]
        targets[uniform.target[uniform.ptr[row] : uniform.ptr[row + 1]]] = True
    assert (side[targets] == "R").all()
    assert abs(dose[targets, G4].mean() - 1.0) < 1e-9  # scaled so a full pulse's mean is one
    assert dose[targets, G4].std() > 0.3  # and it varies by anatomy
    burst = plasticity.compartments(full, circ, spikes=16)  # a pulse of 16 spikes: each 1 / 16
    np.testing.assert_allclose(burst.dose * 16, uniform.dose, rtol=1e-12)


def modulated(fan_in: Callable, synapses: int) -> connectome.Connectome:
    """0 a KC onto 2 (`synapses`, edge 0), 1 a dopaminergic cell onto 2 (edge 1)."""
    base = fan_in([synapses, 50])
    return replace(base, modulatory=None, neurons=base.neurons.assign(
        nt=["acetylcholine", "dopamine", "acetylcholine"]))  # fmt: skip


def test_a_factor_on_the_edge_scales_the_charge_to_the_closed_form(fan_in: Callable) -> None:
    c = modulated(fan_in, 400)
    force = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    t0 = (DELIVERED + 1) * P.dt
    run = lif.prepare(c, P, [force], t0 + conditioning.WINDOW_MS, 0, [2])
    whole = conditioning.mbon(lif.launch(c, run)[0], 0, 2, t0, 0.0, P)
    half = lif.launch(c, run._replace(plastic=(np.array([0]), np.array([0.5], np.float32))))[0]
    got = conditioning.mbon(half, 0, 2, t0, 0.0, P)
    assert abs(got["charge_pc"] - whole["charge_pc"] / 2) < 1e-9
    ge0, ag = 200 * P.gain * lif.G_SYN, np.exp(-P.dt / P.tau_s)
    total = ge0 * ag * (1 - ag ** P.steps(conditioning.WINDOW_MS)) / (1 - ag)
    assert abs(got["charge_pc"] - total * (lif.E_E - conditioning.HOLD_MV) * P.dt / 1000) < 1e-9


def test_a_session_with_a_rule_splits_at_a_spike_and_restores(
    fan_in: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(parallel.gpu, "available", lambda: False)
    c = modulated(fan_in, 100)  # below threshold: the efficacy in force cannot change a spike
    baseline = lif.baseline_ms(c, P)
    kc = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    dan = lif.Stimulus(np.array([1]), FORCE_EVERY_STEP, 30.0, 30.0 + P.dt, driven=True)
    later = lif.Stimulus(np.array([0]), FORCE_EVERY_STEP, 50.0, 50.0 + P.dt)
    read = replace(kc, t0_ms=300.0, t1_ms=300.0 + P.dt)  # the second experience's cue, past
    t0 = 80.0 + (3000 + P.steps(P.delay) + 1) * P.dt  # the first's residual; its delivery

    def run(launch_ms: float | None) -> tuple[session.Session, list[lif.Spikes]]:
        brain = session.Session(c, P, [0, 1], Rule.new(toy(), 2, rule=TEST_RULE))
        return brain, brain.run(80.0, [kc, dan, later], probe=[2], launch_ms=launch_ms)

    whole, a = run(None)
    for split in (baseline + 10.0, baseline + 30.0, baseline + 50.0, 17.3):  # a spike, a pulse
        brain, b = run(split)
        for name in ("w", "k", "dop", "g", "ip3", "camp", "er", "tk", "ts"):
            np.testing.assert_allclose(getattr(brain.rule, name), getattr(whole.rule, name),
                                       rtol=0, atol=1e-12, err_msg=name)  # fmt: skip
        for got, want in zip(b, a, strict=True):
            assert (got.t_ms == want.t_ms).all()
            assert (got.neuron == want.neuron).all()
    assert whole.rule.w[0, 0, G4] != 1.0  # the pairing moved the edge on both replicates
    assert whole.rule.w[0, 0, G4] == whole.rule.w[1, 0, G4]  # commanded spikes: the same record
    # the factor in force on the next launch is w: the second experience's charge scales
    snap = whole.snapshot()
    ratio = float(np.float32(100 * whole.rule.factor(0)[0])) / 100
    assert ratio != 1.0
    probe = whole.run(1800.0, [read], probe=[2])
    fresh = session.Session(c, P, [0, 1])
    fresh.run(80.0, [kc, dan, later], probe=[2])
    plain = fresh.run(1800.0, [read], probe=[2])
    got = conditioning.mbon(probe[0], 0, 2, t0, 80.0, P)["charge_pc"]
    want = conditioning.mbon(plain[0], 0, 2, t0, 80.0, P)["charge_pc"]
    assert abs(got - ratio * want) < 1e-6 * want  # the float32 gain product rounds twice
    # restore brings every field of the rule back, the arrays by value
    whole.restore(snap)
    for name, value in vars(snap[3]).items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(getattr(whole.rule, name), value, err_msg=name)
            assert getattr(whole.rule, name) is not value
    again = whole.run(1800.0, [read], probe=[2])
    assert (again[0].v == probe[0].v).all()
    with pytest.raises(ValueError, match="replicates"):
        session.Session(c, P, [0], Rule.new(toy(), 2))


def test_contacts_mix_linearly_and_saturation_counts_labelled_strengths() -> None:
    r = Rule.new(toy(0.5 * G4_SHARE), 1)
    assert r.w.shape == (1, 1, C) and (r.w == 1).all()
    r.w[0, 0, G4] = 0.1
    r.refresh()  # a direct write to the strengths: the cached factor is refreshed by hand
    assert r.factor(0)[0] == np.float32(0.55)
    assert not r.factor(0).flags.writeable
    assert r.saturated() == 0
    r.w[0, 0, G4] = plasticity.W_MAX
    assert r.saturated() == 1


@pytest.mark.parametrize("rule", [TEST_RULE, SATURABLE])  # a cooperative read saturates at 1
@pytest.mark.parametrize("arm,want", [("dopr1", 8.0), ("dopr2", 0.0)])
def test_a_huge_dose_reaches_the_bound_exactly(arm: str, want: float, rule: dict) -> None:
    r = Rule.new(toy(dose=1e6), 1, arm, rule)
    r.observe([spikes([(0.0, 1), (500.0, 0)])], 1000.0)
    r.apply()
    assert r.w[0, 0, G4] == want
    assert (r.w >= 0).all() and (r.w <= 8).all()


def many(seed: int = 0, n: int = 6, dans: int = 3, edges: int = 14) -> Compartments:
    """`n` KCs on `edges` plastic edges with random shares, `dans` cells dosing random pairs."""
    rng = np.random.default_rng(seed)
    kc_row = np.sort(rng.integers(0, n, edges))
    share = rng.random((edges, C)) * (rng.random((edges, C)) < 0.4)
    share[2] = 0.0  # an unlabelled edge: its strengths stay one
    total = share.sum(1, keepdims=True)
    share = np.where(total > 0, share / np.where(total > 0, total, 1.0), 0.0)
    kc_of, dan_of = np.full(n + dans, -1, np.int32), np.full(n + dans, -1, np.int32)
    kc_of[:n], dan_of[n:] = np.arange(n), np.arange(dans)
    ptr, target, label = [0], [], []
    for _ in range(dans):
        m = rng.integers(2, 6)
        target += rng.integers(0, n, m).tolist()
        label += rng.integers(0, C, m).tolist()
        ptr.append(len(target))
    return Compartments(
        np.arange(edges), kc_row.astype(np.int64), np.arange(n), share, np.arange(n, n + dans),
        np.array(ptr, np.int64), np.array(target, np.int64), np.array(label, np.int64),
        rng.uniform(0.2, 1.5, len(target)), kc_of, dan_of,
    )  # fmt: skip


def dense(r: Rule) -> tuple[np.ndarray, np.ndarray]:
    """The composition over every pair and the factor over every edge, as `apply` once did."""
    rows = r.comp.kc_row
    w = np.where(r.comp.share > 0, r.alpha[:, rows] * r.w + r.beta[:, rows], 1.0)
    w = np.clip(w, 0.0, r.ceiling)
    return w, (1 + (r.comp.share * (w - 1)).sum(-1)).astype(np.float32)


@pytest.mark.parametrize("rule", [TEST_RULE, SATURABLE])
def test_apply_composes_the_touched_pairs_alone_and_equals_the_dense_composition(
    rule: dict,
) -> None:
    # Random records on three replicates through lazy and eager launches: every apply equals the
    # dense composition bit for bit, and only the touched pairs' edges come back as updates.
    comp = many()
    r = Rule.new(comp, 3, rule=rule)
    rng = np.random.default_rng(1)
    t0, cells = 0.0, comp.kc_of.size
    for launch, t1 in enumerate(np.cumsum(rng.uniform(5.0, 400.0, 12))):
        records = [
            spikes(sorted((float(t), int(j)) for t, j in zip(
                rng.uniform(t0, t1, rng.integers(0, 5)), rng.integers(0, cells, 5), strict=False
            )), cells)
            for _ in range(3)
        ]  # fmt: skip
        r.observe(records, float(t1), sweep=launch % 3 == 0)
        want_w, want_f = dense(r)
        moved = np.flatnonzero((r.alpha != 1) | (r.beta != 0))
        assert r.touched.ravel()[moved].all()  # every pair whose map moved is touched
        r.apply()
        assert np.array_equal(r.w, want_w)
        assert np.array_equal(r.factors, want_f)
        assert not r.touched.any()
        assert (r.alpha == 1).all() and (r.beta == 0).all()
        for b in range(3):
            cols, values = r.updates(b)
            assert np.array_equal(values, want_f[b, cols])
            assert r.updates(b)[0].size == 0  # handed over once
        t0 = t1
    assert (r.w[:, 2] == 1).all()  # the unlabelled edge
    assert (r.w != 1).sum() > 10  # the records moved the labelled ones
    assert r.factor(1).dtype == np.float32
    r.refresh()
    assert np.array_equal(r.factors, dense(r)[1])
    assert r.dirty.all()


@pytest.mark.parametrize("rule", [TEST_RULE, SATURABLE])
def test_the_row_blocks_change_no_number_at_any_block_count(
    rule: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A replicate's rows split across threads for the wall alone: one block, every row in one
    # thread, must leave the same strengths, factors, traces and read log as many blocks do.
    comp = many()
    rng = np.random.default_rng(2)
    records, t0 = [], 0.0
    for t1 in np.cumsum(rng.uniform(5.0, 400.0, 10)):
        records.append((
            [spikes(sorted((float(t), int(j)) for t, j in zip(
                rng.uniform(t0, t1, rng.integers(0, 6)), rng.integers(0, comp.kc_of.size, 6),
                strict=False,
            )), comp.kc_of.size) for _ in range(3)],
            float(t1),
        ))  # fmt: skip
        t0 = t1
    runs = {}
    for parts in (1, 2, 5, 13):
        monkeypatch.setattr(plasticity, "partitions", lambda _, p=parts: p)
        r = Rule.new(comp, 3, rule=rule)
        assert r.hits.shape[1] == parts
        for given, t1 in records:
            r.observe(given, t1, reads=True)
            r.apply()
        runs[parts] = r
    one = runs[1]
    for parts, r in runs.items():
        for name in ("w", "factors", "dop", "g", "ip3", "camp", "er", "ts", "k", "tk", "coin"):
            assert np.array_equal(getattr(r, name), getattr(one, name)), (parts, name)
        for got, want in zip(r.reads, one.reads, strict=True):
            assert got.shape == want.shape, (parts, got.shape)
            for pair in np.unique(want[:, 0]):  # each pair's reads keep their time order
                assert np.array_equal(got[got[:, 0] == pair], want[want[:, 0] == pair])
    assert (one.w != 1).sum() > 10  # the records moved the labelled strengths


def test_forked_branches_batch_exactly_as_they_run_one_after_another(
    full: connectome.Connectome, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Six intervals in one launch against six sessions: one record, one set of strengths."""
    # `Session.fork` tiles the state and the rule along the run axis, so a branch carries the
    # history the fork was taken at. All of them run the same `ms`: one state, one block phase.
    from learn2fly.learning import conditioning  # noqa: PLC0415 - the circuit and its probe
    from learn2fly.learning import learning  # noqa: PLC0415 - the cue, the shot and the tonic stimuli
    from learn2fly.validation import reflexes  # noqa: PLC0415 - PARAMS

    monkeypatch.setattr(parallel, "PRECISION", "f64")
    circ = conditioning.circuit(full)
    p, seeds, ms = reflexes.PARAMS, 2, 300.0
    comp = learning.comps(full, circ)
    cue = learning.cue_cells(circ)
    probe = conditioning.probe(circ)
    groups = [learning.stimuli(cue, circ.dans, learning.RECORD, 120.0, isi, p)
              for isi in (0.0, None, 60.0, -60.0, 120.0, 30.0)]  # fmt: skip
    tonic = [learning.tonic_stimuli(comp, circ.sub.n, ms, g) for g in groups]

    def settled() -> session.Session:
        brain = session.Session(circ.sub, p, range(seeds), Rule.new(comp, seeds))
        brain.run(150.0, learning.tonic_stimuli(comp, circ.sub.n, 150.0, []))
        return brain

    batched = settled().fork(len(groups))
    got = batched.run(ms, tonic, probe=probe)
    apart, rules = [], []
    for stims in tonic:
        brain = settled()
        apart += brain.run(ms, stims, probe=probe)
        rules.append(brain.rule)
    assert len(got) == len(groups) * seeds
    for a, b in zip(got, apart, strict=True):
        assert np.array_equal(a.neuron, b.neuron)
        assert np.array_equal(a.t_ms, b.t_ms)
        assert np.array_equal(a.v, b.v)
    want = np.concatenate([r.w for r in rules])
    assert np.array_equal(batched.rule.w, want)
    assert np.array_equal(batched.rule.factors, np.concatenate([r.factors for r in rules]))
    assert (np.abs(want - 1.0) > 1e-6).any()  # the branches moved their strengths
