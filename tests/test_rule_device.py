"""The device rule's advance against plasticity.py's numba loop, which is the oracle."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from learn2fly.core import gpu
from learn2fly.learning import plasticity
from tests.test_causal import m1
from tests.test_plasticity import EQUAL, GATED, GATED_LINEAR, SATURABLE, TEST_RULE

if TYPE_CHECKING:
    from learn2fly.core import connectome

pytestmark = pytest.mark.skipif(not gpu.available(), reason="no CUDA device or toolkit")
# numba's libm and CUDA's differ by ulps and the transduction's sub-interval loop exits on a
# threshold, so the declared tolerance is a strength's 1e-9, not bit equality (gpu-design.md).
TOL = 1e-9
FIELDS = ("dop", "g", "ip3", "camp", "er", "alpha", "beta", "ts", "coin")
ARMS = ((True, True), (False, True), (True, False))  # wt, dopr1's gain off, dopr2 and gq
# 9R's rule: both forms, a cooperative sensor, and each M2 state set to act on every write
CAUSAL = {
    "production, m 0": m1("production", 0.0),
    "level, m 3": m1("level", 3.0),
    "protection": {**m1("production", 0.0), "lam": 50.0, "tau_p": 20000.0},
    "latent": {**m1("production", 0.0), "rho": 0.2, "k_r": 1.0, "theta": 1e-6},
}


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
    consts = plasticity.Rule.new(_toy(n, c), 1, rule=rule).by_col  # (C, 16), read by column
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


def test_rule_cache_is_initialized_on_the_card(monkeypatch):
    comp = _toy(2, 9)._replace(dans=np.array([2]), ptr=np.array([0, 2]),
        target=np.array([0, 1]), label=np.zeros(2, np.int64), dose=np.ones(2),
        kc_of=np.array([0, 1, -1]), dan_of=np.array([-1, -1, 0]))
    rule = plasticity.Rule.new(comp, 2)
    rule.ts[0, 0, 0], rule.ts[0, 1, 0] = 7., 11.
    view, zeros = rule.device_view(), np.zeros

    def bounded(shape, *args, **kwargs):
        assert not isinstance(shape, tuple) or len(shape) != 4, "rule cache allocated on host"
        return zeros(shape, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(np, "zeros", bounded)
        resident = gpu.prepare_rule(view, 2)
    cache = next(t for t in resident.tensors if tuple(t.shape) == (*rule.ts.shape, gpu.PC_FIELDS))
    assert cache.is_cuda
    assert cache[0, :, 0, 0].tolist() == [-1., 0.]
    assert torch.count_nonzero(cache[..., 1:]) == 0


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
            assert np.abs(a - b).max() <= TOL * scale.max(), (
                rule.get("km"),
                on,
                t,
                name,
                float(np.abs(a - b).max()),
            )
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


@pytest.mark.parametrize("seeds", [2, 33])
@pytest.mark.parametrize("normalizer", [1., 3.25])
def test_a_session_advancing_the_rule_in_the_kernel_matches_the_host_rule(
    full: connectome.Connectome, monkeypatch: pytest.MonkeyPatch, seeds: int, normalizer: float
) -> None:
    """The same experience both ways at block resolution: one network, one set of strengths."""
    # At `launch_ms` of one block the host and kernel schedules line up, so the records agree
    # exactly. 33 runs cross the warp width the rule phase once gave one run a lane of.
    from learn2fly.learning import conditioning  # noqa: PLC0415 - the circuit and its probe
    from learn2fly.learning import learning  # noqa: PLC0415 - the tonic stimuli and the cue
    from learn2fly.core import parallel  # noqa: PLC0415 - the switch under test
    from learn2fly.validation import reflexes  # noqa: PLC0415 - PARAMS
    from learn2fly.core import session  # noqa: PLC0415 - the session is the thing under test

    from learn2fly.learning.plasticity import Rule  # noqa: PLC0415 - the rule the session carries

    circ = conditioning.circuit(full)
    p, ms = reflexes.PARAMS, 600.0
    comp = learning.comps(full, circ)
    head = learning.stimuli(learning.cue_cells(circ), circ.dans, learning.RECORD, 300.0, None, p)
    block_ms = p.delay  # one kernel block
    monkeypatch.setattr(session, "_DEVICE_WINDOW_MS", 17.3, raising=False)
    launch = parallel.launch

    def bounded(*args: object, **kwargs: object) -> object:
        a, b = kwargs["window"]
        assert b - a <= p.steps(17.3), "online GPU experience exceeded its window budget"
        return launch(*args, **kwargs)

    monkeypatch.setattr(parallel, "launch", bounded)

    def run(*, on_device: bool) -> tuple[Rule, list]:
        monkeypatch.setattr(parallel, "RULE_ON_DEVICE", on_device)
        rule = Rule.new(comp, seeds)
        rule.normalizer = normalizer
        rule.w[:, comp.share > 0] = normalizer
        rule.refresh()
        brain = session.Session(circ.sub, p, range(seeds), rule)
        stims = learning.tonic_stimuli(comp, circ.sub.n, ms, head)
        got = brain.run(ms, stims, probe=conditioning.probe(circ), launch_ms=block_ms)
        return brain.rule, got

    host, got_h = run(on_device=False)
    dev, got_d = run(on_device=True)
    # Step 5 widened `consts` with the mAChR-B gate, which `rule.cuh` never reads: the absent
    # arm must stay the recorded rule on both paths, which the strength check below proves.
    assert not host.gated
    assert host.consts[13:] == (0.0, 0.0, 0.0)
    assert (np.abs(host.w[:, comp.share > 0] - normalizer) > 1e-6).any()
    for a, b in zip(got_h, got_d, strict=True):
        assert np.array_equal(a.neuron, b.neuron)
        assert np.array_equal(a.t_ms, b.t_ms)
        # The rule's own phase adds a grid sync, which moves phase E's event lists and so the
        # float32 sums by an ulp; the efficacy the two paths hand the kernel is identical.
        assert np.abs(a.v - b.v).max() <= 1e-5
        assert np.abs(a.g - b.g).max() <= 1e-5
    assert np.abs(dev.w - host.w).max() <= TOL
    assert np.array_equal(dev.factors, host.factors)  # the efficacy the kernel read, float32
    for name in ("dop", "g", "ip3", "er", "k", "tk"):
        got, want = getattr(dev, name), getattr(host, name)
        assert np.abs(got - want).max() <= TOL * max(1.0, np.abs(want).max())


@pytest.mark.parametrize("name", ["timing", "latent"])
@pytest.mark.parametrize("on_device", [None, True, False], ids=["bulk", "phase", "host"])
def test_frozen_twins_in_the_live_batch_match_their_own_sessions(
    full: connectome.Connectome, monkeypatch: pytest.MonkeyPatch, name: str,
    on_device: bool | None,
) -> None:  # fmt: skip
    """A rule whose second half is frozen twins (`live` False) in one launch with the live
    half: the live runs reproduce a live session and the twins a frozen one, bit for bit,
    with the rule in bulk, in a phase every block, and on the host."""
    from learn2fly.core import parallel, session  # noqa: PLC0415 - the switch and the session
    from learn2fly.learning import conditioning, learning  # noqa: PLC0415 - as above
    from learn2fly.validation import reflexes  # noqa: PLC0415 - PARAMS

    monkeypatch.setattr(parallel, "RULE_ON_DEVICE", on_device)
    circ = conditioning.circuit(full)
    p, ms, seeds = reflexes.PARAMS, 300.0, 3
    comp = learning.comps(full, circ)
    head = learning.stimuli(learning.cue_cells(circ), circ.dans, learning.RECORD, 100.0, None, p)
    spec = None if name == "timing" else CAUSAL[name]
    still = {**(spec or plasticity.RULE), "eta_a": 0.0, "eta_e": 0.0}
    launch_ms = p.delay if on_device else None  # the phase lines up with the host at one block

    def run(rule: plasticity.Rule, runs: list[int]) -> tuple[plasticity.Rule, list]:
        brain = session.Session(circ.sub, p, runs, rule)
        got = brain.run(ms, learning.tonic_stimuli(comp, circ.sub.n, ms, head), launch_ms=launch_ms)
        got += brain.run(ms, learning.tonic_stimuli(comp, circ.sub.n, ms, []), launch_ms=launch_ms)
        return brain.rule, got

    live, got_live = run(plasticity.Rule.new(comp, seeds, rule=spec), list(range(seeds)))
    twin, got_twin = run(plasticity.Rule.new(comp, seeds, rule=still), list(range(seeds)))
    both = plasticity.Rule.new(comp, 2 * seeds, rule=spec)
    both.live[seeds:] = False
    assert twin.frozen and not both.frozen and not live.frozen
    mixed, got_mixed = run(both, list(range(seeds)) * 2)
    assert (np.abs(live.w - plasticity.W_START) > 1e-6).any()  # the experiences moved strengths
    assert np.array_equal(twin.w, np.full_like(twin.w, plasticity.W_START))
    want = [*got_live[:seeds], *got_twin[:seeds], *got_live[seeds:], *got_twin[seeds:]]
    for a, b in zip(want, got_mixed, strict=True):  # each experience: the live runs, then the twins
        assert np.array_equal(a.neuron, b.neuron)
        assert np.array_equal(a.t_ms, b.t_ms)
    assert np.array_equal(mixed.w[:seeds], live.w)
    assert np.array_equal(mixed.w[seeds:], twin.w)
    assert np.array_equal(mixed.factors[:seeds], live.factors)
    assert np.array_equal(mixed.factors[seeds:], twin.factors)
    for field in ("dop", "g", "ip3", "k", "tk", "ts"):
        assert np.array_equal(getattr(mixed, field)[:seeds], getattr(live, field)), field
        assert np.array_equal(getattr(mixed, field)[seeds:], getattr(twin, field)), field
    both.live[:] = False
    assert both.frozen


@pytest.mark.parametrize(("name", "sweep_ms"),
                         [*((name, np.inf) for name in CAUSAL), ("production, m 0", 50.0)])  # fmt: skip
def test_the_causal_rule_in_the_kernel_matches_its_numba_loop(
    full: connectome.Connectome, monkeypatch: pytest.MonkeyPatch, name: str, sweep_ms: float
) -> None:
    """cuda/causal.cuh against causal.py's loop on one experience at block resolution."""
    # With the sweep off both paths split every pair's intervals at the same events, which
    # M2's protection needs: its susceptibility holds from an interval's start. The production
    # form without M2 does not depend on where an interval splits, so it also runs at the sweep.
    from learn2fly.core import parallel, session  # noqa: PLC0415 - the switch and the session
    from learn2fly.learning import causal, conditioning, learning  # noqa: PLC0415 - as above
    from learn2fly.validation import reflexes  # noqa: PLC0415 - PARAMS

    circ = conditioning.circuit(full)
    p, ms, seeds = reflexes.PARAMS, 600.0, 2
    comp = learning.comps(full, circ)
    head = learning.stimuli(learning.cue_cells(circ), circ.dans, learning.RECORD, 300.0, None, p)
    monkeypatch.setattr(plasticity, "SWEEP_MS", sweep_ms)

    def run(*, on_device: bool) -> tuple[causal.CausalRule, list]:
        monkeypatch.setattr(parallel, "RULE_ON_DEVICE", on_device)
        rule = plasticity.Rule.new(comp, seeds, rule=CAUSAL[name])
        brain = session.Session(circ.sub, p, range(seeds), rule)
        stims = learning.tonic_stimuli(comp, circ.sub.n, ms, head)
        got = brain.run(ms, stims, probe=conditioning.probe(circ), launch_ms=p.delay)
        return brain.rule, got

    host, got_h = run(on_device=False)
    dev, got_d = run(on_device=True)
    assert (np.abs(host.w - plasticity.W_START) > 1e-6).any()  # the experience moved strengths
    for a, b in zip(got_h, got_d, strict=True):
        assert np.array_equal(a.neuron, b.neuron)
        assert np.array_equal(a.t_ms, b.t_ms)
    assert np.abs(dev.w - host.w).max() <= TOL
    assert np.array_equal(dev.factors, host.factors)
    # M2's tag and protection credit a write at its interval's end, so they read the split
    split = ("prot", "tag") if sweep_ms == np.inf else ()
    for field in ("dop", "g", "ip3", "camp", "er", "coin", "k", "tk", *split):
        got, want = getattr(dev, field), getattr(host, field)
        assert np.abs(got - want).max() <= TOL * max(1.0, np.abs(want).max()), field
    both = ~np.isnan(host.latent)
    assert np.array_equal(both, ~np.isnan(dev.latent))
    assert np.abs(dev.latent[both] - host.latent[both]).max(initial=0.0) <= TOL


@pytest.mark.parametrize("name", ["timing", "production, m 0", "protection", "latent"])
def test_a_coarse_launch_replayed_on_the_device_matches_the_host_rule(
    full: connectome.Connectome, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Two experiences in one launch each: the bulk pass against `observe` and `apply`."""
    # The bulk pass splits every pair's intervals where the host does, at its own spikes, its
    # doses and the launch's end, so M2's protection and tag agree too, sweep and all. The
    # second experience continues the first's state, epochs and caches across a launch.
    from learn2fly.core import parallel, session  # noqa: PLC0415 - the switch and the session
    from learn2fly.learning import conditioning, learning  # noqa: PLC0415 - as above
    from learn2fly.validation import reflexes  # noqa: PLC0415 - PARAMS

    circ = conditioning.circuit(full)
    p, ms, seeds = reflexes.PARAMS, 400.0, 3
    comp = learning.comps(full, circ)
    head = learning.stimuli(learning.cue_cells(circ), circ.dans, learning.RECORD, 150.0, None, p)
    spec = None if name == "timing" else CAUSAL[name]

    def run(*, on_device: bool | None) -> tuple[plasticity.Rule, list]:
        monkeypatch.setattr(parallel, "RULE_ON_DEVICE", on_device)
        brain = session.Session(circ.sub, p, range(seeds), plasticity.Rule.new(comp, seeds, rule=spec))
        got = brain.run(ms, learning.tonic_stimuli(comp, circ.sub.n, ms, head))
        got += brain.run(ms, learning.tonic_stimuli(comp, circ.sub.n, ms, []))
        return brain.rule, got

    host, got_h = run(on_device=False)
    dev, got_d = run(on_device=None)
    assert (np.abs(host.w - plasticity.W_START) > 1e-6).any()  # the experiences moved strengths
    for a, b in zip(got_h, got_d, strict=True):
        assert np.array_equal(a.neuron, b.neuron)
        assert np.array_equal(a.t_ms, b.t_ms)
    assert np.abs(dev.w - host.w).max() <= TOL
    assert np.array_equal(dev.factors, host.factors)
    fields = ("dop", "g", "ip3", "camp", "er", "coin", "k", "tk", "ts")
    for field in (*fields, *(("prot", "tag") if spec else ())):
        got, want = getattr(dev, field), getattr(host, field)
        assert np.abs(got - want).max() <= TOL * max(1.0, np.abs(want).max()), field
    if spec:
        both = ~np.isnan(host.latent)
        assert np.array_equal(both, ~np.isnan(dev.latent))
        assert np.abs(dev.latent[both] - host.latent[both]).max(initial=0.0) <= TOL
