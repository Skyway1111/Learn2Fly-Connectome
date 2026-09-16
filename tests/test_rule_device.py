"""The device rule's advance against plasticity.py's numba loop, which is the oracle."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import gpu
import plasticity
from tests.test_plasticity import EQUAL, GATED, GATED_LINEAR, SATURABLE, TEST_RULE

pytestmark = pytest.mark.skipif(not gpu.available(), reason="no CUDA device or toolkit")
# numba's libm and CUDA's differ by ulps and the transduction's sub-interval loop exits on a
# threshold, so the declared tolerance is a strength's 1e-9, not bit equality (gpu-design.md).
TOL = 1e-9
FIELDS = ("dop", "g", "ip3", "camp", "er", "alpha", "beta", "ts", "coin")
ARMS = ((True, True), (False, True), (True, False))  # wt, dopr1's gain off, dopr2 and gq


def state(rng: np.random.Generator, n: int, c: int, rule: dict) -> dict:
    """A spread of live pairs: spent and live dopamine, cold and warm cascades, mixed stamps."""
    live = rng.random((n, c)) < 0.6
    dop = np.where(live, rng.lognormal(-3.0, 3.0, (n, c)), 0.0)  # straddles FLUSH by decades
    return {
        "dop": dop,
        "g": np.where(live, rng.lognormal(-4.0, 2.0, (n, c)), 0.0),
        "ip3": np.where(live, rng.lognormal(-4.0, 2.0, (n, c)), 0.0),
        "camp": rng.random((n, c)) * (rng.random((n, c)) < 0.7),
        "er": rng.random((n, c)) * (rng.random((n, c)) < 0.7),
        "alpha": np.exp(rng.normal(0.0, 0.3, (n, c))),
        "beta": rng.random((n, c)) * rule["w_max"] * 0.1,
        "ts": rng.uniform(-400.0, 0.0, (n, c)),
        "coin": rng.random((n, c)) * 10.0,
        "k": rng.random(n) * 3.0,
        "tk": rng.uniform(-600.0, 0.0, n),
    }


def by_numba(given: dict, t: float, rule: dict, on: tuple[bool, bool]) -> dict:
    """`plasticity._advance` over every pair, the arrays it takes beside them."""
    got = {k: v.copy() for k, v in given.items()}
    n, c = got["dop"].shape
    consts = np.array(plasticity.Rule.new(_toy(n, c), 1, rule=rule).consts)
    touched = np.zeros((n, c), bool)
    hits, n_hits = np.zeros(n * c, np.int64), np.zeros(1, np.int64)
    for i in range(n):
        for q in range(c):
            plasticity._advance(  # noqa: SLF001 - the oracle is the private loop
                i, q, t, got["k"], got["tk"], got["dop"], got["g"], got["ip3"], got["camp"],
                got["er"], got["alpha"], got["beta"], got["ts"], consts, *on, touched,
                got["coin"], hits, n_hits,
            )  # fmt: skip
    got["moved"] = touched
    return got


def _toy(n: int, c: int) -> plasticity.Compartments:
    """The smallest Compartments `Rule.new` accepts for `n` rows and `c` compartments."""
    zero = np.zeros(0, np.int64)
    return plasticity.Compartments(
        zero, zero, np.arange(n), np.zeros((0, c)), zero, np.zeros(1, np.int64), zero, zero,
        np.zeros(0), np.full(n, -1, np.int32), np.full(n, -1, np.int32),
    )  # fmt: skip


def by_device(given: dict, t: float, rule: dict, on: tuple[bool, bool]) -> dict:
    """The same through `rule::advance` on the card."""
    n, c = given["dop"].shape
    consts = np.array(plasticity.Rule.new(_toy(n, c), 1, rule=rule).consts)
    dev = {k: torch.from_numpy(np.ascontiguousarray(v)).cuda() for k, v in given.items()}
    moved = torch.zeros(n * c, dtype=torch.int8, device="cuda")
    gpu.ext().rule_advance(
        *(dev[k] for k in (*FIELDS, "k", "tk")),
        torch.from_numpy(consts).cuda(), float(t), *on, moved,
    )  # fmt: skip
    torch.cuda.synchronize()
    got = {k: v.cpu().numpy() for k, v in dev.items()}
    got["moved"] = moved.cpu().numpy().astype(bool).reshape(n, c)
    return got


@pytest.mark.parametrize("rule", [TEST_RULE, EQUAL, SATURABLE, GATED, GATED_LINEAR])
@pytest.mark.parametrize("on", ARMS)
def test_the_device_advance_matches_the_numba_loop(rule: dict, on: tuple[bool, bool]) -> None:
    rng = np.random.default_rng(7)
    given = state(rng, 96, len(plasticity.COMPARTMENTS), rule)
    for t in (0.0, 1.8, 50.0, 400.0, 4000.0):  # a block, a sweep, a trial, a rest
        want = by_numba(given, t, rule, on)
        got = by_device(given, t, rule, on)
        assert np.array_equal(got["moved"], want["moved"]), t
        for name in (*FIELDS, "k", "tk"):
            a, b = got[name], want[name]
            scale = np.maximum(np.abs(b), 1.0)
            assert np.abs(a - b).max() <= TOL * scale.max(), (rule.get("km"), on, t, name,
                                                              float(np.abs(a - b).max()))
        given = want  # the next step continues the oracle's state, so errors would compound


def test_the_device_advance_holds_a_long_chain_of_doses() -> None:
    """Fifty dosed intervals in a row: the tolerance is on the composed map, not one step."""
    rule, on = plasticity.RULE, (True, True)
    rng = np.random.default_rng(3)
    n, c = 64, len(plasticity.COMPARTMENTS)
    given = state(rng, n, c, rule)
    device, oracle, t = given, {k: v.copy() for k, v in given.items()}, 0.0
    for _ in range(50):
        t += float(rng.uniform(5.0, 300.0))
        dose = rng.random((n, c)) * (rng.random((n, c)) < 0.3)
        oracle = by_numba(oracle, t, rule, on)
        device = by_device(device, t, rule, on)
        for holder in (oracle, device):
            holder.pop("moved", None)
            holder["dop"] = holder["dop"] + dose
    w = np.clip(oracle["alpha"] * 2.0 + oracle["beta"], 0.0, rule["w_max"])
    got = np.clip(device["alpha"] * 2.0 + device["beta"], 0.0, rule["w_max"])
    assert np.abs(got - w).max() <= TOL, float(np.abs(got - w).max())
    assert (np.abs(oracle["coin"]) > 0).any()  # the chain actually drove the rule
