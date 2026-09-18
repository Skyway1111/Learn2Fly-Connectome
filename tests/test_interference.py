"""Step 5's pure functions: the patterns, the grouping, the gate, the comparator, the match."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from learn2fly.core import lif
from learn2fly.learning import conditioning, interference, learning, plasticity
from learn2fly.learning.plasticity import (  # noqa: PLC2701, RUF100 - the gate under test is the rule's
    Rule,
    _gate,
)
from learn2fly.validation import reflexes
from tests.test_plasticity import G4, SATURABLE, TEST_RULE, observed, toy

if TYPE_CHECKING:
    from learn2fly.core import connectome

GATE = {"gate_a": 0.6, "gate_k": 3.0, "gate_n": 2.0}
# The gate has two implementations: the closed form's interval-start scale and the
# transduction's per-node one. Step 5's arms all ran the second, so both are covered.
PATHS = pytest.mark.parametrize("rule", [TEST_RULE, SATURABLE], ids=["closed_form", "quadrature"])


@pytest.fixture(scope="module")
def circ(full: connectome.Connectome) -> conditioning.Circuit:
    return conditioning.circuit(full)


# The patterns and the grouping.


@pytest.mark.parametrize("overlap", interference.OVERLAPS)
def test_b_shares_the_declared_fraction_of_a(circ: conditioning.Circuit, overlap: float) -> None:
    a, b = interference.patterns(circ, overlap)
    assert a.size == b.size
    assert np.isin(b, a).sum() == round(overlap * a.size)
    assert np.unique(b).size == b.size


def test_the_one_third_overlap_is_the_recorded_cs_minus(circ: conditioning.Circuit) -> None:
    """`interference.patterns` at Hige's overlap is `learning.cs_minus`, one home for the CS-."""
    a, b = interference.patterns(circ, learning.OVERLAP)
    assert np.array_equal(b, learning.cs_minus(circ, a))


@pytest.mark.parametrize("overlap", interference.OVERLAPS)
def test_the_four_groups_partition_the_edges_onto_the_primary(
    circ: conditioning.Circuit, overlap: float
) -> None:
    a, b = interference.patterns(circ, overlap)
    sel = interference.groups(circ, a, b)
    stacked = np.stack(list(sel.values()))
    assert (stacked.sum(0) <= 1).all()  # disjoint
    onto = circ.plastic.post.to_numpy() == circ.outputs[conditioning.PRIMARY]
    assert np.array_equal(stacked.any(0), onto)  # and covering


def test_the_shared_share_runs_from_zero_to_one(circ: conditioning.Circuit) -> None:
    a, _ = interference.patterns(circ, 0.0)
    assert interference.shared_share(circ, a, interference.patterns(circ, 0.0)[1]) == 0.0
    assert interference.shared_share(circ, a, a) == 1.0
    shares = [interference.shared_share(circ, *interference.patterns(circ, k))
              for k in interference.OVERLAPS]  # fmt: skip
    assert shares == sorted(shares)


def test_the_cue_override_is_what_reaches_the_session(circ: conditioning.Circuit) -> None:
    """An odour-style Cue's own build is delivered, with the frozen DAN shot behind it."""
    a, b = interference.patterns(circ, learning.OVERLAP)
    marker = lif.Stimulus(np.array([7], np.int32), 3.0, 0.0, 1.0)
    cues = [interference.Cue("odour", a, lambda t0, _p, _ms: [replace(marker, t0_ms=t0)]),
            interference.commanded("b", b, learning.RECORD)]  # fmt: skip
    runner = interference.Runner(circ, reflexes.PARAMS, 1, None, a, circ.dans,
                                 learning.RECORD, "test", cues=cues, weak_hz=0.0)  # fmt: skip
    got = runner.cue_stimuli(a, circ.dans, learning.RECORD, 100.0, None, reflexes.PARAMS)
    assert got == [replace(marker, t0_ms=100.0)]  # the Cue's build, not conditioning.commanded
    shot = runner.cue_stimuli(a, circ.dans, learning.RECORD, 100.0, 200.0, reflexes.PARAMS)
    assert shot[0] == got[0]
    assert len(shot) > 1  # the frozen DAN pulses follow it
    assert all(s.driven for s in shot[1:])


def test_the_weak_background_override_drives_the_unintended_cells(
    circ: conditioning.Circuit,
) -> None:
    a, b = interference.patterns(circ, learning.OVERLAP)
    weak = np.setdiff1d(circ.kcs, np.concatenate((a, b)))
    runner = interference.Runner(circ, reflexes.PARAMS, 1, None, a, circ.dans, learning.RECORD,
                                 "test", cues=[interference.commanded("a", a, learning.RECORD)],
                                 weak_hz=interference.WEAK_HZ, weak_cells=weak)  # fmt: skip
    assert runner.tonic  # `trial` only calls `background` under this
    got = runner.background(None, circ.sub.n, 1000.0)
    assert len(got) == 1
    assert np.array_equal(got[0].neurons, np.sort(weak))
    assert got[0].driven


# The gate.


def test_the_gate_reads_one_when_absent_and_scales_with_the_trace() -> None:
    a, k_half, n = GATE["gate_a"], GATE["gate_k"], GATE["gate_n"]
    assert _gate(5.0, 0.0, k_half, n) == 1.0
    assert _gate(0.0, a, k_half, n) == pytest.approx(1 - a)
    assert _gate(k_half, a, k_half, n) == pytest.approx(1 - a / 2)
    assert _gate(1e6, a, k_half, n) == pytest.approx(1.0)
    assert _gate(99.0, a, k_half, 0.0) == pytest.approx(1 - a)  # the mutant


def test_the_widened_consts_still_name_the_recorded_rule() -> None:
    """Step 5 widened `consts`; `RULE` must still be the recorded rule on the host path."""
    rule = Rule.new(toy(), 1, rule=plasticity.RULE)
    assert len(rule.consts) == 16
    assert rule.consts[13:] == (0.0, 0.0, 0.0)
    assert not rule.gated
    assert plasticity.rule_hash() == "dfacca024c1686ca"


@PATHS
def test_the_absent_arm_leaves_the_strengths_untouched(rule: dict) -> None:
    events = [(0.0, 1), (10.0, 0), (20.0, 0), (30.0, 1)]
    ungated = observed(events, 200.0, rule=rule)
    absent = observed(events, 200.0, rule={**rule, "gate_a": 0.0})
    assert absent.w[0, 0, G4] == ungated.w[0, 0, G4]  # bit for bit, not a tolerance


@PATHS
def test_a_constant_gate_is_exactly_a_rescale_of_both_gains(rule: dict) -> None:
    """The matching control's own test: a scalar gate is absorbed by the gains it multiplies."""
    events = [(0.0, 1), (10.0, 0), (20.0, 0), (30.0, 1)]
    a = 0.4
    constant = {**rule, "gate_a": a, "gate_k": 1.0, "gate_n": 0.0}
    scaled = {**constant, "eta_a": rule["eta_a"] / (1 - a), "eta_e": rule["eta_e"] / (1 - a)}
    plain = observed(events, 200.0, rule=rule).w[0, 0, G4]
    got = observed(events, 200.0, rule=scaled).w[0, 0, G4]
    assert got == pytest.approx(plain, rel=1e-12)


@PATHS
def test_the_gate_suppresses_a_weakly_active_cell_more_than_a_driven_one(rule: dict) -> None:
    """One spike against a 20 Hz train: the write the gate leaves, relative to the absent arm."""
    left = {}
    for name, cue in (("weak", [(100.0, 0)]), ("driven", [(t, 0) for t in range(100, 600, 50)])):
        events = [*cue, (0.0, 1)]
        base = observed(events, 2000.0, rule=rule).w[0, 0, G4]
        gated = observed(events, 2000.0, rule={**rule, **GATE}).w[0, 0, G4]
        left[name] = abs(gated - 1.0) / abs(base - 1.0)
    # The write is exponential in the gated gain, so the share left exceeds `g` itself; what
    # the arm must show is selectivity, the driven cell keeping most and the weak one little.
    assert left["weak"] < 0.6
    assert 0.85 < left["driven"] <= 1.0


def test_the_device_path_refuses_a_gated_rule() -> None:
    gated = Rule.new(toy(), 1, rule={**plasticity.RULE, **GATE})
    assert gated.gated
    with pytest.raises(ValueError, match="no device path"):
        gated.device_view()


# The matched-acquisition scalar.


def test_the_constant_arms_matched_scalar_inverts_its_gate() -> None:
    _, scale = interference.arm_rule("constant", match=True)
    assert scale == pytest.approx(1 / (1 - interference.GATE_A), abs=interference.EXACT)


@pytest.mark.parametrize("arm", list(interference.ARMS))
def test_every_matched_arm_reaches_the_absent_arms_acquisition(arm: str) -> None:
    rule, _ = interference.arm_rule(arm, match=True)
    assert interference.acquisition(rule) == pytest.approx(
        interference.acquisition(plasticity.RULE), rel=1e-9
    )


def test_the_absent_arm_keeps_the_recorded_hash() -> None:
    rule, scale = interference.arm_rule("absent", match=True)
    assert scale == 1.0
    assert plasticity.rule_hash(rule) == "dfacca024c1686ca"


# The comparator.


def test_the_comparator_applies_its_published_update() -> None:
    """Shen 2023 Eq 3 verbatim: the target column alone rises, the rest decays, clipped."""
    fly = interference.Fly(4, outputs=2, beta=0.25, alpha=0.1)
    phi = np.array([1.0, 0.0, 1.0, 0.0])
    fly.learn(phi, 0)
    assert np.array_equal(fly.w[:, 0], 0.25 * phi)
    assert np.array_equal(fly.w[:, 1], np.zeros(4))
    fly.learn(phi, 1)
    assert fly.w[0, 0] == pytest.approx(0.9 * 0.25)
    assert fly.w[0, 1] == pytest.approx(0.25)
    for _ in range(40):
        fly.learn(phi, 0)
    assert fly.w.max() <= 1.0  # the published bound


def test_the_comparators_interference_is_the_cell_overlap(circ: conditioning.Circuit) -> None:
    table = interference.comparator(circ)
    assert np.allclose(table.b_over_a, table.cell_overlap)
    assert table.state.nunique() == 1  # one budget across the overlaps


# The gate as a rule form.


def test_the_off_target_write_is_zero_without_a_weak_spike() -> None:
    """A cell that never fires keeps its strength through the pairing, at any gate."""
    for gate in ({}, interference.GATE_FORMS["a 1 n 8 k 3"]):
        assert interference.off_target({**plasticity.RULE, **gate}, 0.0, draws=1) == 0.0


def test_a_steep_gate_cuts_the_off_target_write_at_the_sourced_rate() -> None:
    """The rate `WEAK_HZ` carries: the gate's whole claim is that it closes this write."""
    rule = {**plasticity.RULE, **interference.GATE_FORMS["a 1 n 8 k 3"]}
    absent = interference.off_target(plasticity.RULE, interference.WEAK_HZ, draws=4)
    gated = interference.off_target(rule, interference.WEAK_HZ, draws=4)
    assert absent > 0.0
    assert 0.0 <= gated < 0.1 * absent


def test_every_declared_gate_form_names_only_rule_keys() -> None:
    keys = set(plasticity.RULE) | set(plasticity.GATE)
    for spec in interference.GATE_FORMS.values():
        assert set(spec) <= keys


def test_the_budget_counts_bytes_beside_states_and_the_comparator_s() -> None:
    """The memory account: every array the backend advances plus the factor, per replicate."""
    r = observed([(100.0, 1), (350.0, 0)], 500.0, rule=TEST_RULE)
    c = r.dop.shape[2]
    arrays = [getattr(r, name) for name in (*plasticity.DEVICE_STATE, "factors")]
    assert r.nbytes == sum(a.nbytes for a in arrays) // r.w.shape[0]
    assert r.nbytes == (9 * c + 2) * 8 + c * 8 + 4  # (N, C) f64 traces, k and tk, w, f32 factor
    fly = interference.Fly(5)
    assert fly.w.nbytes == 5 * 2 * 8


def test_the_voltage_probe_reads_every_kc_at_or_below_rest_under_a_commanded_cue(
    circ: conditioning.Circuit,
) -> None:
    """gate.md "The voltage form": a commanded cue delivers no depolarisation to read."""
    got = interference.voltage_probe(circ, reflexes.PARAMS)
    assert got.cells.tolist() == ["cued", "weak"]
    assert (got.kcs == interference.VOLTAGE_CELLS).all()
    assert got.spikes.loc[0] > 0  # the cue's own forced spikes are recorded
    assert (got.max_mv <= 0.0).all()
    assert (got.steps_above_rest == 0).all()
