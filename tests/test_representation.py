"""Step 6's pure observation models: Turner's criterion, reliability, reuse, the PN controls."""

from __future__ import annotations

import numpy as np
import pandas as pd

from learn2fly.core import lif
from learn2fly.mushroom_body import kenyon, representation


def spikes(times: dict[int, list[float]], n: int = 8) -> lif.Spikes:
    """A raster from {neuron: spike times in trial ms}, the baseline before 0."""
    t = np.concatenate([np.asarray(v, float) for v in times.values()]) if times else np.empty(0)
    nrn = np.concatenate([np.full(len(v), k) for k, v in times.items()]) if times else np.empty(0)
    return lif.Spikes(t, nrn.astype(np.int32), n)


def test_the_bank_is_turner_s_panel_and_names_what_door_lacks() -> None:
    assert len(representation.BANK) == len(representation.TURNER_PANEL) + len(kenyon.MIXTURES)
    assert len(representation.TURNER_PANEL) + len(representation.DROPPED) == 25
    assert set(representation.DROPPED) == {"pentenal", "phenylethanol"}
    assert not set(representation.TURNER_PANEL) & set(representation.DROPPED)
    for label in kenyon.ODOURS.values():  # Chen's three singles are already Turner's
        assert label in representation.TURNER_PANEL


def test_turner_s_criterion_needs_a_bin_above_the_baseline_spread() -> None:
    kc = np.arange(4)
    # 3's baseline puts one spike in each of two 200 ms bins of five: mean 0.4, SD 0.49, so its
    # bar is 0.4 + 3.5 x 0.49 = 2.1 spikes in an evoked bin. 1 fires in the baseline alone.
    noisy = [-600.0, -200.0]
    s = spikes({0: [300.0], 1: [-400.0], 3: [*noisy, 400.0, 500.0]})
    assert representation.responded(s, kc, 1000.0).tolist() == [True, False, False, False]
    louder = spikes({0: [300.0], 1: [-400.0], 3: [*noisy, 400.0, 450.0, 500.0]})
    assert representation.responded(louder, kc, 1000.0).tolist() == [True, False, False, True]
    # a silent baseline has zero spread, so one evoked spike clears 3.5 SDs of nothing
    quiet = representation.responded(spikes({0: [300.0]}), kc, 1000.0)
    assert quiet.tolist() == [True, False, False, False]


def test_turner_s_call_needs_at_least_half_the_trials() -> None:
    kc = np.arange(3)
    got = {
        ("odour", s): spikes({0: [300.0]} if s < 2 else {0: [300.0], 1: [300.0]}) for s in range(4)
    }
    trials, called = representation.turner_code(got, kc, ("odour",), 4, 1000.0)
    assert trials["odour"].tolist() == [4, 2, 0]
    assert called["odour"].tolist() == [True, True, False]  # 2 of 4 is at least half


def test_reliability_joins_the_pair_axes_and_reads_a_perfect_repeat() -> None:
    kc = np.arange(4)
    # Every trial identical, so the count and binary repeats are perfect and the join must hit
    got = {("odour", s): spikes({0: [300.0], 1: [700.0]}) for s in range(4)}
    rel = representation.reliability(got, kc, ("odour",), 4, 1000.0)
    assert set(rel.axis) == {representation.COUNT, representation.BINARY, representation.CHEN}
    keys = set(zip(rel.axis, rel.snr, strict=True))
    pair_keys = {(representation.COUNT, np.inf), (representation.BINARY, np.inf)}
    pair_keys |= {(representation.CHEN, snr) for snr in representation.SNRS}
    assert pair_keys <= keys  # every axis `report` puts in `pairs` has a repeat row to join on
    perfect = np.arctanh(0.999999)
    assert np.isclose(rel[rel.axis == representation.COUNT].repeat_z.iloc[0], perfect)
    assert np.isclose(rel[rel.axis == representation.BINARY].repeat_z.iloc[0], perfect)
    assert (rel.valid <= 1.0).all()


def test_reuse_reports_the_excess_over_the_equal_usage_null() -> None:
    even = pd.DataFrame(np.eye(4, dtype=bool))  # each cell answers one of four odours
    flat = representation.reuse(even)
    assert np.isclose(flat["mean_share"], 0.25)
    assert np.isclose(flat["excess_over_null"], 1.0)  # sum p^2 = 4 * 0.25^2 exactly
    skewed = pd.DataFrame(np.array([[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], bool))
    assert np.isclose(representation.reuse(skewed)["mean_share"], 0.25)
    assert representation.reuse(skewed)["excess_over_null"] > 3  # same sparsity, all in one cell


def test_chen_s_axis_dilutes_a_correlation_and_reports_its_valid_draws() -> None:
    rng = np.random.default_rng(0)
    a = (rng.random(4000) < 0.06).astype(float)
    b = a.copy()
    b[rng.random(4000) < 0.02] = 1.0  # a strongly overlapping second odour
    clean, _, valid = representation.chen_z(a, b, np.inf, 0)
    assert valid == 1.0
    last = clean
    for snr in (3.0, 2.0, 1.0):
        noisy = representation.chen_z(a, b, snr, 0)[0]
        assert 0 < noisy < last  # per-ROI noise only ever lowers the measured correlation
        last = noisy
    silent, _, none = representation.chen_z(np.zeros(4000), np.zeros(4000), np.inf, 0)
    assert none == 0.0
    assert np.isnan(silent)


def test_the_pn_controls_hold_the_marginal_rate_and_move_only_timing(full) -> None:
    sub, _, _ = kenyon.mushroom_body(full)
    named = kenyon.glomeruli(full)
    hz = representation.rates(sub, named, "3-octanol")
    got = {
        timing: representation.stimuli(sub, named, "3-octanol", 0, timing)
        for timing in ("independent", "correlated", "jittered")
    }
    for timing, st in got.items():
        cells = np.concatenate([s.neurons for s in st])
        base = np.concatenate([s.neurons for s in got["independent"]])
        assert np.array_equal(np.sort(cells), np.sort(base))
        total = sum(
            np.mean(s.rate_per_step(1.0)) * np.asarray(s.scale).sum() * (s.t1_ms - s.t0_ms)
            for s in st
        )
        want = hz.sum() * kenyon.ODOUR_MS
        assert np.isclose(total, want, rtol=0.05), timing
    assert len(got["jittered"]) > 1  # one stimulus per latency group
    assert got["correlated"][0].rate_hz.size == round(kenyon.ODOUR_MS)


def test_per_claw_equalises_the_drive_and_keeps_every_other_edge(full) -> None:
    sub, _, _ = kenyon.mushroom_body(full)
    flat = representation.per_claw(sub)
    assert flat.n == sub.n
    edge = representation.pn_to_kc(sub)
    kc = np.concatenate(list(kenyon.kcs(sub).values()))
    claws = np.bincount(sub.post[edge], minlength=sub.n)[kc]
    assert 4 < claws.mean() < 8  # about five claws per KC, the anatomy the branch rests on
    assert np.unique(flat.weight[edge]).size == 1
    assert np.isclose(flat.weight[edge].sum(), sub.weight[edge].sum(), rtol=1e-4)
    assert np.array_equal(flat.weight[~edge], sub.weight[~edge])
    assert np.array_equal(flat.post, sub.post)  # a claw's identity does not move


def test_the_shuffle_keeps_every_degree_and_leaves_the_other_edges_alone(full) -> None:
    sub, _, _ = kenyon.mushroom_body(full)
    null = representation.shuffled_pn_to_kc(sub, 0)
    edge = representation.pn_to_kc(sub)
    before, after = (np.bincount(a, minlength=sub.n) for a in (sub.post, null.post))
    assert np.array_equal(before, after)  # every KC keeps its claw count
    assert np.array_equal(null.ptr, sub.ptr)  # every PN keeps its out-degree
    assert np.array_equal(null.weight, sub.weight)  # a claw's synapse count rides its slot
    assert np.array_equal(null.post[~edge], sub.post[~edge])  # KC-to-MBON edges never move
    assert (null.post[edge] != sub.post[edge]).mean() > 0.9


def test_the_recorded_protocols_sit_where_their_methods_put_them() -> None:
    assert representation.protocol(None) is None
    assert representation.protocol("-2.5") == -2.5
    # Turner: 1:100 in paraffin oil into a tenth of the carrier, "a 1:1,000 effective dilution";
    # Hallem's own delivery sits kenyon.HALLEM_FLOW decades above it
    assert np.isclose(representation.protocol("turner-declared"), representation.TURNER_DELIVERED)
    assert np.isclose(representation.protocol("turner"),
                      representation.TURNER_DELIVERED + kenyon.HALLEM_FLOW)  # fmt: skip
    chen = representation.protocol("chen")
    assert set(chen) >= set(representation.BANK) | set(kenyon.ODOURS)
    for key, name in kenyon.ODOURS.items():  # a blend carries no entry; its components do
        want = representation.CHEN_DELIVERED[key] + kenyon.HALLEM_FLOW
        assert np.isclose(chen[key], want)
        assert np.isclose(chen[name], want)
    assert np.isclose(chen["acetoin"], representation.protocol("turner"))
    # in Chen's rig PA is 1:1,000 against OCT's 1:50 and MCH's 1:37.5
    assert chen["PA"] < chen["OCT"] < chen["MCH"]


def test_a_dilution_reaches_the_prescribed_pn_rates_and_the_stimulus(full) -> None:
    sub, _, _ = kenyon.mushroom_body(full)
    named = kenyon.glomeruli(full)
    pin = representation.rates(sub, named, "3-octanol", kenyon.DOSE_PIN)
    assert np.allclose(pin, representation.rates(sub, named, "3-octanol"))
    lower = representation.rates(sub, named, "3-octanol", kenyon.DOSE_PIN - 1)
    assert (lower <= pin + 1e-9).all()
    assert lower.sum() < pin.sum()
    st = representation.stimuli(sub, named, "3-octanol", 0, "independent", kenyon.DOSE_PIN - 1)
    assert np.allclose(st[0].scale, lower)
