"""The compartment bank: the per-compartment constants, the matched state, and the cascade."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from learn2fly.core import lif
from learn2fly.learning import bank, plasticity
from learn2fly.learning.plasticity import Rule
from learn2fly.mushroom_body import kenyon
from tests.test_plasticity import SATURABLE, TEST_RULE, toy

C = len(plasticity.COMPARTMENTS)
G4, A1 = plasticity.COMPARTMENTS.index("g4"), plasticity.COMPARTMENTS.index("a1")
STATE = ("w", "k", "tk", "dop", "g", "ip3", "camp", "er", "alpha", "beta", "ts", "coin")
BOTH = np.eye(C)[G4] / 2 + np.eye(C)[A1] / 2  # one edge with half its synapses in each column


def events(n: int = 60, seed: int = 0) -> list[tuple[float, int]]:
    """A random KC and DAN stream, the two cells `toy` names."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0.0, 4000.0, n))
    return [(float(x), int(c)) for x, c in zip(t, rng.integers(0, 2, t.size), strict=True)]


def run(rule: dict, table: dict[str, dict] | None = None, t1: float = 5000.0,
        splits: tuple[float, ...] = (1000.0, 2500.0)) -> Rule:  # fmt: skip
    """One replicate on an edge in both banked columns, the record cut at `splits`."""
    r = Rule.new(toy(BOTH), 1, "wt", rule)
    if table is not None:
        r.per_compartment(table)
    stream = events()
    s = lif.Spikes(np.array([t for t, _ in stream]),
                   np.array([i for _, i in stream], np.int32), 3)  # fmt: skip
    for a, b in zip((-np.inf, *splits), (*splits, t1), strict=True):
        keep = (s.t_ms >= a) & (s.t_ms < b)
        r.observe([replace(s, t_ms=s.t_ms[keep], neuron=s.neuron[keep])], b)
        r.apply()
    return r


@pytest.mark.parametrize("rule", [TEST_RULE, SATURABLE, plasticity.RULE])
def test_a_uniform_table_reproduces_the_single_vector(rule: dict) -> None:
    plain, table = run(rule), run(rule, {"g4": rule, "a1": rule})
    for name in STATE:
        assert np.array_equal(getattr(plain, name), getattr(table, name)), name


def test_a_varied_table_moves_only_its_own_column() -> None:
    rule = dict(SATURABLE)
    plain = run(rule)
    varied = run(rule, {"a1": {**rule, "eta_e": 2 * rule["eta_e"]}})
    assert np.array_equal(plain.w[:, :, G4], varied.w[:, :, G4])
    assert not np.array_equal(plain.w[:, :, A1], varied.w[:, :, A1])
    assert np.array_equal(plain.k, varied.k)  # the KC's own trace is one state for both columns


@pytest.mark.parametrize("key", ["tau_k", "w_max"])
def test_the_shared_constants_cannot_differ_by_compartment(key: str) -> None:
    r = Rule.new(toy(BOTH), 1, "wt", TEST_RULE)
    with pytest.raises(ValueError, match="every compartment"):
        r.per_compartment({"a1": {**TEST_RULE, key: 2 * TEST_RULE[key]}})


def test_a_varied_rule_has_no_device_path() -> None:
    r = Rule.new(toy(BOTH), 1, "wt", SATURABLE)
    r.device_view()  # the ungated single vector still has one
    r.per_compartment({"a1": {**SATURABLE, "tau_i": 123.0}})
    r._view = None  # noqa: SLF001 - the view is cached from the call above
    with pytest.raises(ValueError, match="RULE_ON_DEVICE"):
        r.device_view()


def test_a_forked_rule_keeps_one_constants_table() -> None:
    r = Rule.new(toy(BOTH), 2, "wt", SATURABLE)
    r.per_compartment({"a1": {**SATURABLE, "tau_i": 123.0}})
    assert r.tile(3).by_col.shape == (C, 16)
    assert np.array_equal(r.tile(3).by_col, r.by_col)


def test_the_arms_differ_only_in_their_constants() -> None:
    made = {}
    for arm, columns in bank.ARMS.items():
        r = Rule.new(toy(BOTH), 1)
        r.per_compartment({k: {**plasticity.RULE, "km": v * plasticity.RULE["vmax"]}
                           for k, v in columns.items()})  # fmt: skip
        made[arm] = r
    counts = {arm: (r.states, r.w.shape, r.dop.shape, r.k.shape) for arm, r in made.items()}
    assert len(set(counts.values())) == 1, counts
    assert made["bank"].varied and not made["one fast"].varied
    assert not np.array_equal(made["bank"].by_col, made["one slow"].by_col)


class Sub:
    """The circuit's graph as `bank.patterns` reads it: cells by KC class."""

    def __init__(self, sizes: dict[str, int]) -> None:
        self.cells, at = {}, 0
        for name, n in sizes.items():
            self.cells[name] = np.arange(at, at + n)
            at += n

    def select(self, types: list[str]) -> np.ndarray:
        for name, names in kenyon.CLASSES.items():
            if types == names:
                return self.cells[name]
        raise KeyError(types)


class Circ:
    def __init__(self, sub: Sub) -> None:
        self.sub = sub
        self.kcs = np.concatenate([sub.cells[name] for name in bank.BANK["classes"]])


@pytest.mark.parametrize("overlap", [0.0, 1 / 3, 1.0])
def test_the_patterns_are_one_prefix_per_class_at_the_overlap(overlap: float) -> None:
    sub = Sub({"g": 100, "a/b": 200, "a'/b'": 50})
    a, b = bank.patterns(Circ(sub), overlap, fraction=0.1)
    assert a.size == b.size == 30  # 10 gamma and 20 a/b, one prefix each
    for name, want in (("g", 10), ("a/b", 20)):
        cells = sub.cells[name]
        assert np.isin(a, cells).sum() == want
        assert np.isin(b, cells).sum() == want
        # the shared cells are the class's own prefix, so the overlap holds inside each class
        assert np.isin(b[np.isin(b, cells)], a).sum() == round(overlap * want)
    assert np.array_equal(a, np.unique(a)) or overlap == 1.0


# Benna and Fusi 2016's cascade, against the equations it cites.


def reference(u: np.ndarray, drive: np.ndarray, n: float = 2.0, alpha: float = 0.25) -> np.ndarray:
    """Their eq (9) and eq (10), one variable at a time, with u_(m+1) = 0."""
    m = u.shape[1]
    out = u.copy()
    for s in range(u.shape[0]):
        for i in range(1, m + 1):
            below = u[s, i] if i < m else 0.0
            if i == 1:
                out[s, 0] = u[s, 0] + drive[s] - n**-1 * alpha * (u[s, 0] - below)
            else:
                out[s, i - 1] = (u[s, i - 1]
                                 + n ** (-2 * i + 2) * alpha * (u[s, i - 2] - u[s, i - 1])
                                 - n ** (-2 * i + 1) * alpha * (u[s, i - 1] - below))  # fmt: skip
    return out


def test_the_cascade_steps_its_own_equations() -> None:
    rng = np.random.default_rng(1)
    fly = bank.Cascade(4, 6)
    fly.u = rng.normal(size=fly.u.shape)
    for _ in range(3):
        want = reference(fly.u, drive := rng.normal(size=4))
        fly.step(drive)
        assert np.allclose(fly.u, want, rtol=0, atol=1e-15)


def test_the_cascade_moves_liquid_between_beakers_and_leaks_only_at_the_end() -> None:
    # C_k u_k is the liquid in beaker k, so the total changes by the input and the last leak
    # alone: the check ties `into` and `out` to C_k = 2^(k-1) and g_(k,k+1) = 2^(-k-2).
    depth = 8
    fly = bank.Cascade(1, depth)
    c_k = 2.0 ** np.arange(depth)
    g_last = 2.0 ** (-depth - 2)
    rng = np.random.default_rng(2)
    fly.u = rng.normal(size=fly.u.shape)
    for _ in range(5):
        was, last = float((fly.u @ c_k)[0]), float(fly.u[0, -1])
        fly.step(drive := rng.normal(size=1))
        assert float((fly.u @ c_k)[0]) - was == pytest.approx(
            float(drive[0]) - g_last * last, abs=1e-12
        )
    assert fly.into[0] == 0.0
    assert fly.out[0] == pytest.approx(0.125)
    assert fly.state == depth


def test_the_cascade_reads_its_first_variable() -> None:
    fly = bank.Cascade(3, 4)
    phi = np.array([1.0, 1.0, 0.0])
    fly.step(-phi)
    assert fly.read(phi) == pytest.approx(-2.0)
    assert fly.read(np.array([0.0, 0.0, 1.0])) == 0.0


def test_the_cascade_is_sized_on_the_rule_s_own_accounts() -> None:
    """Allocated: the rule's states over two chains a unit; independent: its drivers, one chain."""
    r = Rule.new(toy(BOTH), 1, "wt", TEST_RULE)
    got = bank.sizings(r, 1)
    assert got == {"allocated": r.states // 2, "independent": 2}  # one KC row in two columns
    assert bank.Cascade(1, got["independent"]).state == 2
