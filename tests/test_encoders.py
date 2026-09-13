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
    stimuli = encoders.stimuli(full, loom)
    p = lif.Params(gain=1.0)
    steps = p.steps(loom.t_end + 300)
    ptr, nrn, _ = lif._raster(full.n, stimuli, steps, p.dt, seed=0)
    forced = np.repeat(np.arange(steps), np.diff(ptr)) * p.dt
    assert forced.size > 0
    assert forced.min() >= loom.t0_ms + encoders.DELAY_MS
    assert forced.max() < loom.t_end + encoders.DELAY_MS
    side = full.neurons.somaSide.to_numpy()
    for s, t in zip(stimuli, encoders.LOOM_TYPES, strict=True):
        assert (full.neurons.type.to_numpy()[s.neurons] == t).all()
        assert (side[s.neurons] == encoders.SIDE).all()
        assert s.scale.max() <= 1
        assert s.scale.min() > 0
    assert 5 < np.unique(nrn).size < 40  # a few recruited cells, not the population


def test_direct_drive_is_the_epsp_train_of_the_expected_spikes(
    fan_in: Callable,
) -> None:
    c = fan_in([1])
    p = lif.Params(gain=1.0)
    stimulus = lif.Stimulus(np.array([0]), 100.0, 10.0, 60.0)
    drive = encoders.direct_drive_mv(c, p, [stimulus], target=1)
    k = p.tau_s / (p.tau_m - p.tau_s)
    want = np.zeros(200)
    for t_spike in range(10, 60):  # 0.1 expected spikes per ms, each one w_syn into g
        at = t_spike + round(p.delay)  # delivered 2 ms later
        t = np.arange(200 - at)
        want[at:] += 0.1 * p.w_syn * k * (np.exp(-t / p.tau_m) - np.exp(-t / p.tau_s))
    assert drive.size >= 200  # the tail runs past the stimulus
    assert np.allclose(drive[:200], want)
    assert (
        0.1 < drive.max() < 0.1375
    )  # rising to rate x w_syn x tau_s, 0.1375 mV, at 50 ms
    assert drive[150] < 0.01  # and decayed 90 ms after the input ends
    halved = encoders.direct_drive_mv(
        c,
        p,
        [lif.Stimulus(np.array([0]), 100.0, 10.0, 60.0, np.array([0.5]))],
        target=1,
    )
    assert np.allclose(halved[:200], want / 2)
