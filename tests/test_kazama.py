"""The Kazama preparation, its event detector and the clamp current."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from learn2fly.core import lif
from learn2fly.olfaction import kazama, operating

if TYPE_CHECKING:
    from learn2fly.core import connectome


def test_the_detector_counts_events_by_onset_and_reads_each_from_its_own_baseline() -> None:
    """Three inward events, one riding another's tail, one under the floor; Kazama's rule."""
    t = np.arange(0, 400, kazama.SAMPLE_MS)
    trace = np.zeros_like(t)
    for onset, amplitude in ((50, 10.0), (60, 6.0), (200, 1.0), (300, 20.0)):
        after = t >= onset
        trace[after] -= amplitude * np.exp(-(t[after] - onset) / 9.3)
    onsets, amplitudes = kazama.detect(trace)
    assert onsets.size == 3  # the 1 pA event is under the floor
    assert np.abs(onsets * kazama.SAMPLE_MS - np.array([50, 60, 300])).max() <= 2
    assert 8 < amplitudes[0] < 10.5  # smoothing rounds the peak
    assert 4 < amplitudes[1] < 6.5  # read from the first event's tail, not from zero
    assert 16 < amplitudes[2] < 20.5
    assert kazama.detect(np.zeros(100))[0].size == 0
    assert kazama.detect(trace * 0.05)[0].size == 0  # every event under the floor


def test_resample_bins_the_kernel_step_onto_the_recordings_interval() -> None:
    x = np.arange(25, dtype=float)
    assert kazama.resample(x, 0.1, 1.0).tolist() == [4.5, 14.5]


def test_the_clamp_current_is_inward_negative_at_the_hold() -> None:
    g = np.zeros((4, 3))
    g[0, 1] = 1.0  # 1 nS of ge at -65 mV: 65 pA inward
    g[1, 2] = 1.0  # 1 nS of gi: 5 pA inward too, E_I -60 sitting above the hold
    assert lif.clamp_current(g, kazama.HOLD_MV).tolist() == [0.0, -65.0, -5.0]
    assert kazama.HOLD_MV == operating.EPSC_HOLD_MV == -65.0


def test_the_preparation_puts_the_papers_rates_on_its_orns_and_solves_its_own_leak(
    full: connectome.Connectome,
) -> None:
    prep = kazama.preparation(full)
    hz = lif.spontaneous(prep)
    assert (hz[prep.select(["ORN_DM4"])] == 4.0).all()
    assert (hz[prep.select(["ORN_VM2"])] == 7.0).all()
    assert (hz[prep.select(["ORN_DM1"])] == lif.SPONTANEOUS[operating.ORN]).all()
    assert lif.spontaneous(full)[full.select(["ORN_DM1"])][0] > 28  # Dweck's row on the default
    assert prep.reference is prep
    p = lif.Params(gain=lif.NETWORK_GAIN)
    dm4 = full.select(["DM4_adPN"])
    assert (lif.operating_point(prep, p)[0][dm4] > lif.operating_point(full, p)[0][dm4]).all()
    own, every, n_own, n_all = kazama.arrivals(prep, int(dm4[0]))
    assert own == 4.0 * n_own
    assert every > own
    assert n_all > n_own


def test_the_unitary_rows_follow_the_closed_form(full: connectome.Connectome) -> None:
    p = lif.Params(gain=lif.NETWORK_GAIN)
    u = kazama.unitary(full, p, "DM6")
    assert abs(u["epsp_mv"] - operating.EPSP_MV) < 0.05  # the pin, on DM6's median connection
    g, _, _ = operating.unitary_waveform(full, p, "DM6")
    assert abs(u["epsc_pa"] - g.max() * (lif.E_E - kazama.HOLD_MV)) < 1e-9
    assert 10 < u["half_width_ms"] < 60


def test_the_targets_carry_every_row_the_table_reads() -> None:
    table = pd.read_parquet(kazama.TARGETS)
    obs = operating.scalar_rows(table).set_index(["observable", "glomerulus"])
    assert obs.index.is_unique
    train = table[table.observable == "train 20 Hz"]
    assert train.t_ms.tolist() == [50.0 * k for k in range(operating.TRAIN_N)]
    assert train.value.iloc[0] == 100.0
    assert (train.value.diff().iloc[1:] < 30).all()
    fv = table[table.observable == "rate at potential"]
    assert fv.v_mv.tolist() == [-65.0, -60.0, -55.0, -50.0, -45.0, -40.0]
    assert fv.value.is_monotonic_increasing
    for key in (
        ("event rate", "DM4"),
        ("event amplitude", "DM4"),
        ("spontaneous EPSC", ""),
        ("uEPSC charge", "VM2"),
        ("uEPSP half-width", "VM2"),
        ("voltage SD", ""),
    ):
        assert key in obs.index
    for name in ("uEPSC", "uEPSP", "input resistance"):
        assert [g for (o, g) in obs.index if o == name] == list(kazama.GLOMERULI)
