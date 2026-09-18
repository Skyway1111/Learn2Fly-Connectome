"""Step 9's persistence instrument: the background spans, the fast-variable gap, the histories."""

from __future__ import annotations

import numpy as np
import pytest

from learn2fly.learning import learning, persistence, plasticity
from learn2fly.learning.plasticity import Rule
from tests.test_plasticity import TEST_RULE, toy

SPAN_MS = 600000.0  # of background a rate row draws
RATE_TOL = 0.25  # a Poisson draw of this length reads its rate within this share


def instrument() -> learning.OneKC:
    return learning.OneKC(plasticity.RULE, learning.TILING["gamma1pedc"])


def test_a_blocked_span_draws_no_dan_spike() -> None:
    """Berry's block is a rate of zero over a window, and the KC rate runs through it."""
    kc = instrument()
    spans = [(0.0, SPAN_MS, learning.TONIC["dan_hz"]), (SPAN_MS, 2 * SPAN_MS, 0.0)]
    events = persistence.background_events(kc, spans, seed=3)
    early = [cell for t, cell in events if t < SPAN_MS]
    late = [cell for t, cell in events if t >= SPAN_MS]
    assert any(cell > 0 for cell in early)  # the DAN row is cell 1 and up
    assert late  # the KC rate keeps drawing through the blocked window
    assert all(cell == 0 for cell in late)


def test_a_span_draws_its_own_rate() -> None:
    """Each span's DAN spikes come at that span's rate, so a driven window is a multiple."""
    kc = instrument()
    for rate in (learning.TONIC["dan_hz"], 10 * learning.TONIC["dan_hz"]):
        events = persistence.background_events(kc, [(0.0, SPAN_MS, rate)], seed=5)
        dan = sum(cell > 0 for _, cell in events)
        assert abs(dan / (rate * SPAN_MS / 1000) - 1) < RATE_TOL


def test_the_fast_gap_ignores_the_strengths() -> None:
    """Branches that share a raster hold `k`, `dop`, `g` and `ip3` equal at any strength."""
    rule = Rule.new(toy(np.eye(len(plasticity.COMPARTMENTS))[0]), 4, "wt", TEST_RULE)
    rule.k[:] = 0.5
    rule.dop[:] = 0.25
    rule.w[0] *= 2.0  # one branch's strengths differ and no fast variable does
    assert persistence.fast_gap(rule, 2) == 0.0
    rule.ip3[3] += 1e-9
    assert persistence.fast_gap(rule, 2) > 0.0


def test_a_history_writes_only_where_it_pairs() -> None:
    """A cue with no shot leaves the strength on a silent background; the pairing moves it."""
    kc = instrument()
    reads = [persistence.LEAD_MS + persistence.SETTLE_MS]
    plan = persistence.History([persistence.LEAD_MS], [], [], 2.0)
    assert persistence.history(kc, plan, reads)[0] == 2.0
    paired = persistence.History([persistence.LEAD_MS], [persistence.LEAD_MS], [], 2.0)
    assert persistence.history(kc, paired, reads)[0] < 2.0


@pytest.mark.parametrize(
    ("geometry", "reminder"),
    [
        (learning.RECORD, learning.RECORD),
        (persistence.YANG_TRAINING, persistence.YANG_REMINDER),
    ],
)
def test_a_history_delivers_the_geometries_it_declares(
    geometry: learning.Geometry, reminder: learning.Geometry
) -> None:
    """The durations are read off the event list, not the constants: a 1 s cue with four pulses
    at 2 Hz, and Yang's 1 min cue with 12 pulses at 5 s and 1 min reminders."""
    plan = persistence.History([persistence.LEAD_MS], [persistence.LEAD_MS], [], 2.0,
                               geometry=geometry, reminders=[persistence.YANG_AT_MS],
                               reminder=reminder)  # fmt: skip
    got = persistence.delivered(instrument(), plan)
    assert got["cues"] == got["reminders"] == 1
    assert got["cue_spikes"] == geometry.cue_ms * geometry.hz / 1000
    assert got["cue_ms"] == geometry.cue_ms
    assert got["reminder_spikes"] == reminder.cue_ms * reminder.hz / 1000
    assert got["reminder_ms"] == reminder.cue_ms
    assert got["pulses"] == len(geometry.pulses)
    assert got["train_ms"] == pytest.approx(geometry.pulses[-1] + learning.burst(geometry)[-1])


def test_the_recovery_protocols_read_after_every_cue_has_ended() -> None:
    """Yang's durations as declared, and every read of either protocol settled after its cue."""
    yang = persistence.RECOVERY[1]
    assert yang.training.cue_ms == yang.reminder.cue_ms == learning.MINUTE_MS
    assert yang.training.pulses == tuple(5000.0 * k for k in range(12))
    assert yang.reminder.pulses == ()
    for protocol in persistence.RECOVERY:
        reminders, reads = persistence.recovery_schedule(protocol)
        assert reads[0] >= persistence.LEAD_MS + protocol.training.cue_ms + persistence.SETTLE_MS
        assert reads[1] < reminders[0]
        for t, read in zip(reminders, reads[2:-1], strict=True):
            assert read >= t + protocol.reminder.cue_ms + persistence.SETTLE_MS
        assert reads[-1] > reminders[-1] + protocol.reminder.cue_ms
