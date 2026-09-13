"""The CUDA kernel against lif.run: parity, per-run params, chaining, overflow, both precisions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

import gpu
import lif
import reflexes
from lif import Stimulus

if TYPE_CHECKING:
    from collections.abc import Callable

    import connectome

pytestmark = pytest.mark.skipif(not gpu.available(), reason="no CUDA device or toolkit")
P = lif.Params(gain=0.55)
FORCE_EVERY_STEP = 1000 / P.dt


def pairs(s: lif.Spikes) -> list[tuple[int, int]]:
    return sorted(zip(np.rint(s.t_ms / P.dt).astype(int).tolist(), s.neuron.tolist(), strict=True))


def cpu(job: lif.Job) -> lif.Spikes:
    return lif.run(job.c, job.p, job.duration_ms, stimuli=job.stimuli, seed=job.seed)


def test_f64_matches_cpu_on_the_sugar_subgraph_for_both_rules_and_a_ramp(
    sub5k: connectome.Connectome,
) -> None:
    c = sub5k
    sugar = c.select(reflexes.SUGAR)
    sweet = Stimulus(sugar, 100.0, 20.0, 300.0)
    ramp = reflexes.loom(sugar, 20.0, 300.0)
    fitted = lif.Params(gain=P.gain, inh_ratio=2.0, tau_m=15.0, tau_s=7.0, refractory=4.9)
    jobs = [
        lif.Job(c, P, 300.0, [sweet], 1),
        lif.Job(c, lif.Params(gain=P.gain, refractory_input="accumulate"), 300.0, [sweet], 1),
        lif.Job(c, fitted, 300.0, [ramp], 2),
    ]
    out, _ = gpu.run_many(c, jobs, precision="f64")
    for job, got in zip(jobs, out, strict=True):
        assert isinstance(got, lif.Spikes)
        assert got.neuron.size > 1000
        assert pairs(got) == pairs(cpu(job))


def test_f64_matches_cpu_on_the_full_graph_for_the_gate_trials(full: connectome.Connectome) -> None:
    jobs = reflexes.trials(full, reflexes.PARAMS, 0)
    out, _ = gpu.run_many(full, jobs, precision="f64")
    for job, got in zip(jobs, out, strict=True):
        assert isinstance(got, lif.Spikes)
        assert pairs(got) == pairs(cpu(job))


def test_each_run_gets_its_own_params(full: connectome.Connectome) -> None:
    mixed = lif.Params(gain=0.484, inh_ratio=1.82, tau_m=28.1, tau_s=9.1, refractory=2.69)
    typed = lif.Params(
        gain=0.644, inh_ratio=3.94, tau_m=10.1, tau_s=7.7, refractory=4.24,
        refractory_input="accumulate",
    )  # fmt: skip
    sweet = Stimulus(full.select(reflexes.SUGAR), 100, 200, 800)
    jobs = [lif.Job(full, p, 1000, [sweet], 0) for p in (reflexes.PARAMS, mixed, typed)]
    out, _ = gpu.run_many(full, jobs, precision="f64")
    assert len({len(pairs(g)) for g in out}) == 3  # three different brains
    for job, got in zip(jobs, out, strict=True):
        assert pairs(got) == pairs(cpu(job))


def test_chaining_carries_the_state_spike_for_spike(full: connectome.Connectome) -> None:
    """Sugar in the first call only, so the second call's raster is empty and the state is all."""
    sweet = Stimulus(full.select(reflexes.SUGAR), 100, 200, 400)
    whole = lif.Job(full, reflexes.PARAMS, 700, [sweet], 0)
    one = gpu.run_many(full, [whole], precision="f64")
    first = lif.Job(full, reflexes.PARAMS, 400, [sweet], 0)
    head, state = gpu.run_many(full, [first], precision="f64")
    rest = lif.Job(full, reflexes.PARAMS, 300, [], 0)
    tail, _ = gpu.run_many(full, [rest], state, precision="f64")
    chained = pairs(head[0]) + [(t + 4000, n) for t, n in pairs(tail[0])]
    assert chained == pairs(one[0][0])
    assert any(t >= 4000 for t, _ in chained)


def test_an_overflowed_run_is_flagged_alone(full: connectome.Connectome) -> None:
    sweet = Stimulus(full.select(reflexes.SUGAR), 100, 200, 800)
    hot = lif.Params(gain=0.97, inh_ratio=0.27, tau_m=14.5, tau_s=12.0, refractory=1.0)
    jobs = [lif.Job(full, reflexes.PARAMS, 1000, [sweet], 0), lif.Job(full, hot, 1000, [sweet], 0)]
    out, _ = gpu.run_many(full, jobs)
    assert isinstance(out[0], lif.Spikes)
    assert isinstance(out[1], OverflowError)


def test_f32_keeps_the_gate_outcomes(full: connectome.Connectome) -> None:
    """Float32 is the production mode: same pass or fail per check as the CPU kernel, 3 seeds."""
    for seed in range(3):
        jobs = reflexes.trials(full, reflexes.PARAMS, seed)
        want = reflexes.checks(reflexes.numbers(full, [cpu(j) for j in jobs]))
        got = reflexes.checks(reflexes.numbers(full, gpu.run_many(full, jobs)[0]))
        values = [(c.label, c.value) for c in got]
        assert [c.ok for c in got] == [c.ok for c in want], (seed, values)


def test_small_graph_closed_forms_hold_in_both_precisions(fan_in: Callable) -> None:
    c = fan_in([600, -200])
    force = Stimulus(np.array([0, 1]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    params = [lif.Params(gain=P.gain, inh_ratio=r) for r in (0.5, 1.0, 2.0)]
    jobs = [lif.Job(c, p, 100.0, [force], 0) for p in params]
    for precision in ("f64", "f32"):
        out, _ = gpu.run_many(c, jobs, precision=precision)
        for job, got in zip(jobs, out, strict=True):
            assert pairs(got) == pairs(cpu(job))
