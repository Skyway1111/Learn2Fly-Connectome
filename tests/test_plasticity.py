"""The timing rule: closed forms, event order, receptor arms, launch splits, the session's copy."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import conditioning
import lif
import parallel
import plasticity
import session
from plasticity import Compartments, Rule
from tests.test_lif import DELIVERED, FORCE_EVERY_STEP, P

if TYPE_CHECKING:
    from collections.abc import Callable

    import connectome

C = len(plasticity.COMPARTMENTS)
G4, G5 = plasticity.COMPARTMENTS.index("g4"), plasticity.COMPARTMENTS.index("g5")
TEST_RULE = {"tau_k": 400.0, "tau_d": 900.0, "tau_i": 700.0, "eta_a": 0.003, "eta_e": 0.005,
             "tau_a": 300.0, "tau_e": 500.0, "beta": 0.2}  # fmt: skip
EQUAL = {**TEST_RULE, "tau_i": 900.0}  # the cascade at the dopamine's constant: the limit forms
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

    def rhs(_: float, y: np.ndarray) -> list[float]:
        k, d, g, i, a, e, _acc = y
        return [-k / tau_k, -d / tau_d, (d - g) / tau_i, (g - i) / tau_i,
                -a / tau_a + k * d + beta * d, -e / tau_e, k * d]  # fmt: skip

    y, t, pot = np.zeros(7), events[0][0], 0.0
    for t_next, cell in [*events, (t1, -1)]:
        if t_next > t:
            y = solve_ivp(rhs, (t, t_next), y, rtol=1e-12, atol=1e-15).y[:, -1]
        t = t_next
        if cell == 1:
            y[1] += 1.0
        elif cell == 0:
            pot += y[3]
            y[5] += y[3]
            y[0] += 1.0
    return dict(zip(("k", "dop", "g", "ip3", "camp", "er", "acc"), y, strict=True)) | {"pot": pot}


def state(r: Rule, t1: float) -> dict[str, float]:
    k = float(r.k[0, 0] * np.exp(-(t1 - r.tk[0, 0]) / r.consts[0]))
    return {"k": k, **{name: float(getattr(r, name)[0, 0, G4])
                       for name in ("dop", "g", "ip3", "camp", "er")}}  # fmt: skip


@pytest.mark.parametrize("rule", [TEST_RULE, EQUAL])
def test_the_event_loop_matches_scipy_on_a_two_spike_train(rule: dict) -> None:
    events = [(100.0, 1), (350.0, 0), (600.0, 1), (700.0, 0), (700.0, 1)]
    r = observed(events, 1500.0, rule=rule)
    want = integrated(events, 1500.0, rule)
    got = state(r, 1500.0)
    for name, value in got.items():
        assert abs(value - want[name]) < 1e-9, name
    # `apply` took acc and pot onto u once: eta_e pot - eta_a acc, then cleared them
    assert abs(r.u[0, 0] - (rule["eta_e"] * want["pot"] - rule["eta_a"] * want["acc"])) < 1e-9
    assert r.acc[0, 0, G4] == r.pot[0, 0, G4] == 0.0
    assert r.states == 1 + 3 * C


def test_order_decides_which_drive_moves() -> None:
    tau_k, tau_d = TEST_RULE["tau_k"], TEST_RULE["tau_d"]
    tau_kd = 1 / (1 / tau_k + 1 / tau_d)
    # KC first: no IP3 was there to read, so only the coincidence integral over the DAN's tail
    r = observed([(100.0, 0), (300.0, 1)], 1000.0)
    assert r.u[0, 0] < 0
    acc = np.exp(-200 / tau_k) * tau_kd * (1 - np.exp(-700 / tau_kd))
    assert abs(r.u[0, 0] + TEST_RULE["eta_a"] * acc) < 1e-12
    # DAN first: the KC spike reads the IP3 the dose made, and the integral runs on D's tail
    r = observed([(100.0, 1), (300.0, 0)], 1000.0)
    acc = np.exp(-200 / tau_d) * tau_kd * (1 - np.exp(-700 / tau_kd))
    pot = integrated([(100.0, 1), (300.0, 0)], 1000.0, TEST_RULE)["pot"]
    assert pot > 0
    assert abs(r.u[0, 0] - (TEST_RULE["eta_e"] * pot - TEST_RULE["eta_a"] * acc)) < 1e-9
    # no DAN: every trace but k stays exactly 0, and so does u
    r = observed([(100.0, 0), (400.0, 0)], 1000.0)
    assert r.u[0, 0] == 0.0
    assert all(getattr(r, name).sum() == 0.0 for name in ("dop", "g", "ip3", "camp", "er"))


def test_the_same_record_through_any_launch_split_is_one_state() -> None:
    events = [(100.0, 1), (350.0, 0), (600.0, 1), (700.0, 0)]
    whole = observed(events, 1500.0)
    for splits in ((350.0,), (600.0,), (123.4, 350.0, 600.0, 1400.0)):
        split = observed(events, 1500.0, splits=splits)
        for name in ("u", "k", "dop", "g", "ip3", "camp", "er"):
            np.testing.assert_allclose(getattr(split, name), getattr(whole, name), rtol=0,
                                       atol=1e-12, err_msg=name)  # fmt: skip


def test_each_receptor_arm_deletes_its_branch_and_nothing_else() -> None:
    events = [(100.0, 1), (350.0, 0), (600.0, 1), (700.0, 0)]
    wt = observed(events, 1500.0)
    dopr1 = observed(events, 1500.0, arm="dopr1")
    assert dopr1.camp.sum() == 0.0  # no cAMP, no depression: the potentiation alone
    assert dopr1.u[0, 0] > 0
    for name in ("k", "dop", "g", "ip3", "er"):
        np.testing.assert_array_equal(getattr(dopr1, name), getattr(wt, name), err_msg=name)
    for arm in ("dopr2", "gq"):
        off = observed(events, 1500.0, arm=arm)
        assert off.g.sum() == off.ip3.sum() == off.er.sum() == 0.0
        assert off.u[0, 0] < 0  # the coincidence branch alone: depression under both orders
        for name in ("k", "dop", "camp"):
            np.testing.assert_array_equal(getattr(off, name), getattr(wt, name), err_msg=name)
    # the wild type is their sum: eta_e pot from the IP3 branch, -eta_a acc from cAMP's
    assert abs(wt.u[0, 0] - (dopr1.u[0, 0] + observed(events, 1500.0, arm="dopr2").u[0, 0])) < 1e-12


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
    moved, right = rule.u[0] != 0, side[comp.kc_row] == "R"
    assert moved.any()
    assert (comp.share[moved, G5] > 0).all()
    assert right[moved].all()
    assert (comp.share[~moved & right, G5] == 0).all()
    table = circ.plastic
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
        for name in ("u", "k", "dop", "g", "ip3", "camp", "er", "tk", "ts"):
            np.testing.assert_allclose(getattr(brain.rule, name), getattr(whole.rule, name),
                                       rtol=0, atol=1e-12, err_msg=name)  # fmt: skip
        for got, want in zip(b, a, strict=True):
            assert (got.t_ms == want.t_ms).all()
            assert (got.neuron == want.neuron).all()
    assert whole.rule.u[0, 0] != 0.0  # the pairing moved the edge on both replicates
    assert whole.rule.u[0, 0] == whole.rule.u[1, 0]  # commanded spikes: the same record
    # the factor in force on the next launch is exp(u): the second experience's charge scales
    snap = whole.snapshot()
    ratio = float(np.float32(100 * np.float32(np.exp(whole.rule.u[0, 0])))) / 100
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
