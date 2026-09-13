"""The CUDA kernel against lif.run: parity, per-run params, the baseline, censoring, both
precisions."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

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
# Every step-5 rule off identity, the values the plan names for parity.
RULES = {"size_power": 0.5, "release": 0.5, "tau_rec": 500.0, "modulatory": 0.3}
# The step-3 within-type fit: a brain with a taste path and activity after the stimulus ends,
# where PARAMS since step 5 is a quiet brain whose sugar trials make no downstream spike.
ACTIVE = lif.Params(
    gain=0.644, inh_ratio=3.94, tau_m=10.1, tau_s=7.7, refractory=4.24,
    refractory_input="accumulate",
)  # fmt: skip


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
    # A per-ms ramp with a per-neuron scale, the two Stimulus features the encoder uses.
    ramp = Stimulus(sugar, np.linspace(0, 150, 280), 20.0, 300.0, np.linspace(0.2, 1, sugar.size))
    fitted = lif.Params(gain=P.gain, inh_ratio=2.0, tau_m=15.0, tau_s=7.0, refractory=4.9)
    jobs = [
        lif.Job(c, P, 300.0, [sweet], 1),
        lif.Job(c, lif.Params(gain=P.gain, refractory_input="accumulate"), 300.0, [sweet], 1),
        lif.Job(c, fitted, 300.0, [ramp], 2),
        lif.Job(c, lif.Params(gain=P.gain, **RULES), 300.0, [sweet], 1),
        lif.Job(c, lif.Params(gain=P.gain, size_power=0.2, release=0.8), 300.0, [ramp], 2),
        lif.Job(c, lif.Params(gain=P.gain, release=0.1, tau_rec=100.0), 300.0, [sweet], 1),
    ]
    out = gpu.run_many(c, jobs, precision="f64")
    # 100 Hz sugar with release 0.5 and tau_rec 500 depletes the GRN synapses to about 4%, so
    # the RULES jobs barely propagate; the release 0.1, tau_rec 100 job and the first three do.
    assert out[0].neuron.size > 1000
    assert out[5].neuron.size > out[0].count(sugar, 0, 300) + 500
    for job, got in zip(jobs, out, strict=True):
        assert isinstance(got, lif.Spikes)
        assert pairs(got) == pairs(cpu(job))


@pytest.mark.parametrize("p", [reflexes.PARAMS, replace(ACTIVE, **RULES)])
def test_f64_matches_cpu_on_the_full_graph_for_the_gate_trials(
    full: connectome.Connectome, p: lif.Params
) -> None:
    jobs = reflexes.trials(full, p, 0)
    out = gpu.run_many(full, jobs, precision="f64")
    for job, got in zip(jobs, out, strict=True):
        assert isinstance(got, lif.Spikes)
        assert pairs(got) == pairs(cpu(job))


def test_rule_table_has_one_column_per_distinct_rule_set(sub5k: connectome.Connectome) -> None:
    params = [lif.Params(gain=P.gain, size_power=s) for s in (0.0, 0.5, 0.5, 1.0)]
    params.append(lif.Params(gain=P.gain, release=0.3, tau_rec=200.0))
    jobs = [job for p in params for job in reflexes.trials(sub5k, p, 0)]
    table, col = gpu._tables(sub5k, jobs, torch.float64)
    assert table.shape == (sub5k.n, 4, len(gpu.FIELDS))
    assert col == [0] * 7 + [2] * 14 + [3] * 7 + [1] * 7
    assert table[:, 0, 0].eq(1).all()
    assert (table[:, 2, 0].cpu().numpy() == lif.scale(sub5k, params[1])).all()
    release, tau_rec = lif.depression(sub5k, params[-1])
    assert (release == 0.3).sum() > 0.9 * sub5k.n  # the default, except the ORNs
    assert (table[:, 1, 1].cpu().numpy() == release).all()
    assert np.allclose(table[:, 1, 2].cpu().numpy(), np.exp(-params[-1].dt / tau_rec))


def test_each_run_gets_its_own_params(full: connectome.Connectome) -> None:
    mixed = lif.Params(gain=0.484, inh_ratio=1.82, tau_m=28.1, tau_s=9.1, refractory=2.69)
    typed = lif.Params(
        gain=0.644, inh_ratio=3.94, tau_m=10.1, tau_s=7.7, refractory=4.24,
        refractory_input="accumulate",
    )  # fmt: skip
    sweet = Stimulus(full.select(reflexes.SUGAR), 100, 200, 800)
    jobs = [lif.Job(full, p, 1000, [sweet], 0) for p in (reflexes.PARAMS, mixed, typed)]
    out = gpu.run_many(full, jobs, precision="f64")
    assert len({len(pairs(g)) for g in out}) == 3  # three different brains
    for job, got in zip(jobs, out, strict=True):
        assert pairs(got) == pairs(cpu(job))


def test_the_baseline_precedes_every_run_on_both_kernels(full: connectome.Connectome) -> None:
    """A run starts a second into the spontaneous drive: the ORNs spike at their recorded rate
    before 0 ms, central cells respond, and the f64 GPU agrees with the CPU through it all."""
    p = replace(ACTIVE, **{**RULES, "release": 0.1, "tau_rec": 100.0})
    job = lif.Job(full, p, 300, [Stimulus(full.select(reflexes.SUGAR), 100, 100, 300)], 0)
    got = gpu.run_many(full, [job], precision="f64")[0]
    assert pairs(got) == pairs(cpu(job))
    orns = full.select(["ORN_DM6", "ORN_VM2", "ORN_DA1"])
    hz = got.rate(orns, -lif.BASELINE_MS, 0)
    assert 9 < hz < 12.5  # lif.SPONTANEOUS's 10.7 Hz over the second
    assert got.rate(orns, 0, 300) > 9
    central = np.flatnonzero(lif.spontaneous(full) == 0)
    assert got.count(central, -lif.BASELINE_MS, 0) > 1000  # the baseline is not silent
    assert got.t_ms.min() >= -lif.BASELINE_MS


def test_a_run_past_a_cap_is_censored_alone_with_its_records_kept(
    full: connectome.Connectome,
) -> None:
    sweet = Stimulus(full.select(reflexes.SUGAR), 100, 200, 800)
    hot = lif.Params(gain=0.97, inh_ratio=0.27, tau_m=14.5, tau_s=12.0, refractory=1.0)
    jobs = [lif.Job(full, reflexes.PARAMS, 1000, [sweet], 0), lif.Job(full, hot, 1000, [sweet], 0)]
    out = gpu.run_many(full, jobs)
    assert not out[0].censored
    assert out[1].censored
    assert out[1].t_ms.size > 100_000  # the records to the cap, a lower bound on the count
    assert out[1].t_ms.max() < 1000


def test_f32_keeps_the_gate_outcomes(full: connectome.Connectome) -> None:
    """Float32 is the production mode: same pass or fail per check as the CPU kernel, 3 seeds."""
    for seed in range(3):
        jobs = reflexes.trials(full, reflexes.PARAMS, seed)
        p = reflexes.PARAMS
        want = reflexes.checks(reflexes.numbers(full, p, [cpu(j) for j in jobs]))
        got = reflexes.checks(reflexes.numbers(full, p, gpu.run_many(full, jobs)))
        values = [(c.label, c.value) for c in got]
        assert [c.ok for c in got] == [c.ok for c in want], (seed, values)


def test_small_graph_closed_forms_hold_in_both_precisions(fan_in: Callable) -> None:
    c = fan_in([600, -200])
    force = Stimulus(np.array([0, 1]), FORCE_EVERY_STEP, 10.0, 10.0 + P.dt)
    params = [lif.Params(gain=P.gain, inh_ratio=r) for r in (0.5, 1.0, 2.0)]
    jobs = [lif.Job(c, p, 100.0, [force], 0) for p in params]
    for precision in ("f64", "f32"):
        out = gpu.run_many(c, jobs, precision=precision)
        for job, got in zip(jobs, out, strict=True):
            assert pairs(got) == pairs(cpu(job))
