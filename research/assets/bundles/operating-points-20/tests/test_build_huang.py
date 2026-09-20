"""Repeated trials estimate variability within flies, not between flies."""

import numpy as np
import pandas as pd


def test_multiscale_counts_include_empty_bins_and_trial_edges():
    from learn2fly.build.build_huang import spike_statistics

    got = spike_statistics(np.array([0., 999., 1000., 1999.]))
    assert np.isclose(got["fano_1000ms"], 1.5)  # counts [2, 2, 0, 0, 0]
    assert got["first_second"] == 2 and got["last_second"] == 0
    assert got["bursts"] == 1
    longer = spike_statistics(np.array([0., 999., 1000., 1999.]), seconds=10.)
    assert np.isclose(longer["fano_1000ms"], 16/9)
    assert spike_statistics(np.array([4500.]), seconds=10.)["last_second"] == 0


def test_spike_counts_keep_the_fly_as_the_sampling_unit():
    from learn2fly.build.build_huang import by_fly

    trials = pd.DataFrame({"type": ["PPL101"]*4, "fly": [1, 1, 2, 2],
                           "count": [1, 3, 8, 12], "seconds": [5.]*4,
                           "bursts": [0, 1, 2, 3]})
    got = by_fly(trials)
    assert np.allclose(got.rate_hz, [.4, 2.])
    assert np.allclose(got.fano, [1., .8])
    assert np.allclose(got.burst, [.25, .25])
