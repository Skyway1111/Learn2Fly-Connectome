"""The loom encoder: the drive ends with expansion, the drive convolution is the EPSP train."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

import encoders
import lif

if TYPE_CHECKING:
    from collections.abc import Callable

    import connectome


def test_loom_stimuli_end_with_expansion_plus_the_delay(
    full: connectome.Connectome,
) -> None:
    loom = encoders.Loom()
    p = lif.Params(gain=1.0)
    stimuli = encoders.stimuli(full, loom, p)
    steps = p.steps(loom.t_end + 300)
    side = full.neurons.somaSide.to_numpy()
    _, nrn, _ = lif._raster(full.n, stimuli, steps, p.dt, seed=0)
    assert 2 < np.unique(nrn).size < 40  # a few recruited cells, not the population
    for s, t in zip(stimuli, encoders.LOOM_TYPES, strict=True):
        # LC4's 0.6 mV component is under one expected spike per loom, so its raster can be
        # empty at a seed; the bounds hold on whichever seeds force it.
        forced = np.concatenate([
            np.repeat(np.arange(steps), np.diff(lif._raster(full.n, [s], steps, p.dt, k)[0]))
            for k in range(4)
        ]) * p.dt  # fmt: skip
        assert forced.size > 0
        assert forced.min() >= loom.t0_ms + encoders.DELAY_MS[t] - p.delay - 1
        assert forced.max() < loom.t_end + encoders.DELAY_MS[t] - p.delay
        assert (full.neurons.type.to_numpy()[s.neurons] == t).all()
        assert (side[s.neurons] == encoders.SIDE).all()
        assert s.scale.max() <= 1
        assert s.scale.min() > 0


def test_deconvolution_inverts_the_epsp_and_the_clipped_drive_bounds_the_component() -> (
    None
):
    """Unclipped, the increment reproduces the component exactly; clipped, from above."""
    loom = encoders.Loom(r_v_ms=20.0, start_deg=10.0)
    t = np.arange(loom.t0_ms, loom.t_end)
    for p in (lif.Params(gain=1.0), lif.Params(gain=0.5, tau_m=12.0, tau_s=8.0)):
        for name, v in encoders.components(loom, t).items():
            back = np.convolve(encoders.deconvolve(v, p), encoders.epsp(p))[
                1 : v.size + 1
            ]
            assert np.allclose(back, v, atol=1e-4)  # the EPSP is cut at ten tau_m
        for name, (ms, want, got) in encoders.drive(loom, p).items():
            expanding = ms < loom.t_end + encoders.DELAY_MS[name]
            assert (got >= want - 1e-4).all()
            assert np.abs(got[expanding] - want[expanding]).max() < 0.1 * want.max()
            assert got[~expanding].max() > 0.3 * want.max()  # the membrane's tail
            assert (want[~expanding] == 0).all()
        res = encoders.residual(loom, p)
        assert 0 < res["LC4"] < 0.3 and 0 < res["LPLC2"] < 0.3  # noqa: PT018 - one claim


def test_direct_drive_is_the_epsp_train_of_the_expected_spikes(
    fan_in: Callable,
) -> None:
    c = fan_in([1])
    p = lif.Params(gain=1.0)
    stimulus = lif.Stimulus(np.array([0]), 100.0, 10.0, 60.0)
    drive = encoders.direct_drive_mv(c, p, [stimulus], target=1)
    k = p.tau_s / (p.tau_m - p.tau_s)
    unit = (
        lif.G_SYN * lif.resistance(c, p)[1] * (lif.E_E - p.v_rest)
    )  # mV per spike, linear
    want = np.zeros(200)
    for t_spike in range(
        10, 60
    ):  # 0.1 expected spikes per ms, each one `unit` of drive
        at = t_spike + round(p.delay)  # delivered 2 ms later
        t = np.arange(200 - at)
        want[at:] += 0.1 * unit * k * (np.exp(-t / p.tau_m) - np.exp(-t / p.tau_s))
    assert drive.size >= 200  # the tail runs past the stimulus
    assert np.allclose(drive[:200], want)
    plateau = 0.1 * unit * p.tau_s  # rate x unit x tau_s, approached over the 50 ms
    assert 0.7 * plateau < drive.max() < plateau
    assert drive[150] < 0.1 * drive.max()  # and decayed 90 ms after the input ends
    halved = encoders.direct_drive_mv(
        c,
        p,
        [lif.Stimulus(np.array([0]), 100.0, 10.0, 60.0, np.array([0.5]))],
        target=1,
    )
    assert np.allclose(halved[:200], want / 2)
