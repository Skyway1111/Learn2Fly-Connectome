"""Step 9's induction instrument: the homogeneity the ceiling row rests on, and its geometries."""

from __future__ import annotations

import numpy as np

from learn2fly.learning import induction, learning, plasticity
from learn2fly.learning.learning import OneKC

SCALES = (2.0, 4.0)  # the ceiling and the start move together by these
FAST = {**learning.STEP3, "tau_k": learning.SCAN_K, **learning.clearance(100.0),
        "eta_a": 5.469857741887107e-05, "eta_e": 0.03813045670235644}  # fmt: skip


def test_the_map_is_homogeneous_in_the_start_and_the_ceiling() -> None:
    """Scaling `W_MAX` and the start together scales the strength and leaves every ratio."""
    # The ceiling row's finding is this identity: `w -> a w + W_MAX b`, so a start given as a
    # share of the ceiling reads one set of ratios at every ceiling.
    base = OneKC(FAST)
    want = [base.strength(isi, w0=1.0) for isi in learning.PINNED]
    for scale in SCALES:
        toy = OneKC({**FAST, "w_max": plasticity.W_MAX * scale})
        got = [toy.strength(isi, w0=scale) for isi in learning.PINNED]
        assert got == [scale * w for w in want]


def test_the_affine_map_predicts_a_third_start() -> None:
    """Two starts identify a pairing's map, which then predicts any other start exactly."""
    toy = OneKC(FAST)
    a, b, fixed = induction.affine_map(toy, learning.PINNED[1], learning.HANDLER)
    for start in (0.5, 3.0):
        got = induction.strength_after(toy, learning.PINNED[1], learning.HANDLER, start)
        assert np.isclose(got, a * start + b, rtol=1e-12, atol=1e-12)
    assert np.isclose(a * fixed + b, fixed, rtol=1e-12)


def test_the_dose_geometry_is_hige_s_train() -> None:
    """`train(n)` puts n pulses at 2 Hz under a cue that lasts at least as long as the train."""
    for pulses in (1, 4, 120):
        geometry = induction.train(pulses)
        assert len(geometry.pulses) == pulses
        assert geometry.pulses[-1] == induction.PULSE_GAP_MS * (pulses - 1)
        assert geometry.cue_ms >= geometry.pulses[-1]
        assert geometry.read_ms == learning.RECORD.cue_ms


def test_a_tonic_rate_override_reaches_the_draw() -> None:
    """`OneKC(background=...)` draws that rate, so the rate rows are not TONIC's."""
    quiet = OneKC(FAST, 1, background={**learning.TONIC, "dan_hz": 0.0, "kc_hz": 0.0})
    assert quiet.run([], [60000.0], w0=2.0, tonic=True)[0, 0] == 2.0
    loud = OneKC(FAST, 1, background={**learning.TONIC, "dan_hz": 20.0})
    assert loud.run([], [60000.0], w0=2.0, tonic=True)[0, 0] != 2.0
