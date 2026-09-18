"""Step 7's pure functions: the contrast algebra, the history matching, the stream's bookkeeping."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from learn2fly.learning import interference, learning, retention
from learn2fly.learning.plasticity import Rule
from tests.test_plasticity import G4, SATURABLE, TEST_RULE, spikes, toy

EDGE = np.array([True])  # the toy's one plastic edge, `cued`'s boolean selector
# A DAN burst, then KC spikes inside and after the dopamine it built: both arms of the rule.
EVENTS = [(10.0, 1), (12.0, 1), (40.0, 0), (60.0, 0), (400.0, 0)]
RULES = pytest.mark.parametrize("rule", [TEST_RULE, SATURABLE], ids=["closed_form", "quadrature"])


def histories(w0: list[float], rule: dict) -> Rule:
    """One replicate per history on the toy, differing only in the strength they start from."""
    r = Rule.new(toy(), len(w0), "wt", rule)
    r.w[:, 0, G4] = w0
    r.refresh()
    return r


# The contrast algebra against the affine closed form.


@RULES
def test_both_contrasts_contract_by_the_rules_own_affine_coefficient(rule: dict) -> None:
    n = len(retention.HISTORIES)
    r = histories([0.4, 1.0, 2.0, 3.0][:n], rule)
    start = retention.strengths(r, EDGE, n)
    r.observe([spikes(EVENTS)] * n, 500.0)
    alpha = float(r.alpha[0, 0, G4])  # the map the rule composed, before `apply` resets it
    r.apply()
    got, gap = retention.affine(retention.strengths(r, EDGE, n), start)
    assert gap < 1e-12  # every history's per-edge contraction is one number
    assert got == pytest.approx(alpha, rel=1e-12)
    assert alpha != 1.0  # the events moved the map, so the check is not vacuous


@RULES
def test_the_unmodified_arm_can_hold_while_the_contrast_contracts(rule: dict) -> None:
    """The review's counterexample: an inert rest is an operating-point read, not retention."""
    r = histories([1.0], rule)
    r.observe([spikes(EVENTS)], 500.0)
    a, b = float(r.alpha[0, 0, G4]), float(r.beta[0, 0, G4])
    fixed = b / (1 - a)  # the strength this rule and these events map to itself
    n = len(retention.HISTORIES)
    r2 = histories([fixed - 0.5, fixed, fixed + 0.5, fixed + 1.0][:n], rule)
    start = retention.strengths(r2, EDGE, n)
    r2.observe([spikes(EVENTS)] * n, 500.0)
    r2.apply()
    now = retention.strengths(r2, EDGE, n)
    moved = abs(float(now[retention.BASE, 0, 0] / start[retention.BASE, 0, 0]) - 1)
    contraction, _ = retention.affine(now, start)
    assert moved < 1e-3  # the rest holds to a thousandth
    assert abs(1 - contraction) > moved  # while the contrast contracts further than that


def test_the_affine_ratio_skips_a_contrast_below_the_floor() -> None:
    base = [[1.0, 1.0]]
    start = np.array([[[1.0, 0.5]], base, [[1.0, 2.0]], [[1.0, 3.0]]][: len(retention.HISTORIES)])
    now = np.array([[[1.0, 0.75]], base, [[1.0, 1.5]], [[1.0, 2.0]]][: len(retention.HISTORIES)])
    got, gap = retention.affine(now, start)
    assert got == pytest.approx(0.5)  # the second edge alone, the first is undefined
    assert np.isnan(gap) or gap == pytest.approx(0.0)


# The history matching.


def test_one_history_is_unmodified_and_it_is_the_contrasts_base() -> None:
    absent = [k for k, (_, isi) in enumerate(retention.HISTORIES) if isi is None]
    assert absent == [retention.BASE]
    named = dict(retention.HISTORIES)
    assert named["depressed"] == interference.FORWARD_MS  # the forward shot
    assert named["reversal"] == interference.REVERSAL_MS  # step 5's reversal convention
    # The potentiated arm's whole train clears the cue, so its spikes read IP3 and never
    # accumulate the coincidence: the last burst spike lands before the cue's onset.
    last = retention.BACKWARD_MS + learning.RECORD.pulses[-1] + learning.burst(learning.RECORD)[-1]
    assert named["potentiated"] == retention.BACKWARD_MS
    assert last < 0


def test_a_contrast_row_reads_each_history_against_the_unmodified_arm() -> None:
    w = np.array([[[0.5]], [[1.0]], [[2.0]], [[3.0]]])
    charge = np.array([[10.0], [20.0], [50.0], [60.0]])
    rows = retention.contrast_rows(w, charge, np.array([1.0]), weak_hz=2.0)
    assert [row["history"] for row in rows] == ["depressed", "reversal", "potentiated"]
    assert [row["contrast_w"] for row in rows] == [-0.5, 1.0, 2.0]
    assert [row["contrast_pc"] for row in rows] == [-10.0, 30.0, 40.0]
    assert rows[0]["contrast_log"] == pytest.approx(np.log(0.5))
    assert rows[0]["rest_w"] == 1.0  # the base's own level, never a retention cell


def test_retention_divides_each_event_by_its_own_history_at_t0() -> None:
    table = pd.DataFrame([
        {"history": "depressed", "event": "t0", "contrast_w": -0.4, "contrast_log": -0.2,
         "contrast_pc": -8.0},
        {"history": "potentiated", "event": "t0", "contrast_w": 1.0, "contrast_log": 0.5,
         "contrast_pc": 20.0},
        {"history": "depressed", "event": "retrieval", "contrast_w": -0.2, "contrast_log": -0.1,
         "contrast_pc": -2.0},
        {"history": "potentiated", "event": "retrieval", "contrast_w": 0.5, "contrast_log": 0.25,
         "contrast_pc": 5.0},
    ])  # fmt: skip
    got = retention.retention(table)
    assert list(got.event.unique()) == ["retrieval"]  # the acquisition row is never a ratio
    assert got.r_w.tolist() == [0.5, 0.5]
    assert got.r_log.tolist() == [0.5, 0.5]
    assert got.r_pc.tolist() == [0.25, 0.25]


def test_strengths_are_branch_major_as_the_runs_are() -> None:
    r = histories([0.4, 1.0, 2.0, 0.8, 2.0, 4.0], TEST_RULE)  # three branches of two seeds
    w = retention.strengths(r, EDGE, 3)
    assert w.shape == (3, 2, 1)
    assert w[0, :, 0].tolist() == [0.4, 1.0]  # branch 0 holds the first two runs
    assert w[2, :, 0].tolist() == [2.0, 4.0]


# The stream's bookkeeping.


class Cells:
    """The pattern side alone: `stream_cues` and the comparator read nothing else off a circuit."""

    kcs = np.arange(200, 400)
    plastic = pd.DataFrame({"pre": np.repeat(np.arange(200, 400), 2),
                            "post": np.zeros(400, int)})  # fmt: skip


def test_stream_cues_are_the_frozen_size_drawn_independently_and_reproducibly() -> None:
    cues = retention.stream_cues(Cells(), 5, fraction=0.1)
    assert [cue.name for cue in cues] == [f"c{k}" for k in range(5)]
    assert {cue.cells.size for cue in cues} == {20}
    assert all(np.unique(cue.cells).size == cue.cells.size for cue in cues)
    assert [c.cells.tolist() for c in retention.stream_cues(Cells(), 5, fraction=0.1)] == [
        c.cells.tolist() for c in cues
    ]
    assert len({cue.cells.tobytes() for cue in cues}) == 5  # independent draws, not one pattern


def test_the_comparator_reports_each_cue_against_its_own_load() -> None:
    cues = retention.stream_cues(Cells(), 4, fraction=0.1)
    fly = interference.Fly(200, outputs=1)
    got = retention.stream_comparator(Cells(), cues, fly)
    assert list(got.index) == [0, 1, 2, 3]
    assert [got.loc[k, k + 1] for k in range(4)] == [1.0, 1.0, 1.0, 1.0]  # its own load is 1
    assert (got.loc[0].dropna() >= 1.0).all()  # alpha 0 never decays, so a read only grows
    assert np.isnan(got.loc[3, 1])  # a cue not yet learned has no row at that load
