"""The mushroom-body circuit and APL's compartments: the boundary, the rates, the transform."""

from __future__ import annotations

import numpy as np

from learn2fly.core import lif
from learn2fly.mushroom_body import kenyon


def test_apl_light_depolarises_without_spikes_and_drives_inhibition(fan_in) -> None:
    c = fan_in([-20])
    c.neurons.loc[0, "type"] = "APL"
    p = lif.Params(gain=1)
    light = lif.Stimulus(np.array([0]), 0.0, 2.0, 42.0, conductance_ns=10.0)
    run = lif.prepare(c, p, [light], 80.0, 0, [0, 1])
    assert run.force_nrn.size == 0
    s = lif.launch(c, run)[0]
    rest = lif.operating_point(c, p)[0]
    assert s.count(np.array([0]), 0.0, 80.0) == 0
    assert s.v[0, p.steps(40)] > rest[0] + 10
    assert s.v[1, p.steps(40)] < rest[1] - 1
    assert s.v[0, -1] < s.v[0, p.steps(40)]


def test_the_circuit_keeps_its_anatomy_with_a_silent_boundary_and_resting_pns(full) -> None:
    sub, rows, share = kenyon.mushroom_body(full)
    assert sub.n == 16157
    assert rows.size == 11652
    assert 0.2 < share < 0.25
    inside = np.ones(sub.n, bool)
    inside[rows] = False
    assert (sub.in_synapses[inside] == full.in_synapses[full.select(["KCab-m"])][:1]).any()
    hz = lif.spontaneous(sub)
    assert (hz[inside] == 0).all()
    assert (hz[rows][hz[rows] > 0] == kenyon.PN_REST_HZ).all()
    assert 200 < (hz[rows] > 0).sum() < 260  # the uniglomerular cholinergic PNs on the boundary
    assert lif.terminals(sub).sum() == (hz > 0).sum()
    weight_onto_boundary = np.abs(sub.weight[np.isin(sub.post, rows)]).sum()
    assert weight_onto_boundary == 0


def test_olsen_and_door_give_the_odour_its_pn_rates() -> None:
    assert np.isclose(kenyon.pn_rate(12.0), kenyon.OLSEN[0] / 2)  # sigma is the half-maximum
    assert kenyon.pn_rate(0.0) == 0.0
    oct_hz = kenyon.odour_rates("OCT")
    assert 40 < len(oct_hz) < 60
    assert (oct_hz >= 0).all()
    assert oct_hz.max() <= kenyon.DOOR_SCALE[1]
    mix = kenyon.odour_rates("4O:1M")
    parts = 0.8 * oct_hz + 0.2 * kenyon.odour_rates("MCH")
    assert np.allclose(mix, parts.clip(upper=kenyon.DOOR_SCALE[1]))


def test_apl_splits_into_graded_nodes_that_keep_every_contact(full) -> None:
    sub, _, _ = kenyon.mushroom_body(full)
    split = kenyon.apl_compartments(sub, full)
    apl = split.select(["APL"])
    assert apl.size == 2 * (len(kenyon.MB_NEUROPILS) + 1)
    assert split.n == sub.n + apl.size  # the two whole cells keep their rows, contactless
    assert split.select(["APL_whole"]).tolist() == sub.select(["APL"]).tolist()
    assert np.isclose(np.abs(split.weight).sum(), np.abs(sub.weight).sum())
    assert (lif.resistance(split)[apl] == lif.R_IN["APL"][1] / 1000).all()
    assert (lif.by_family(split, lif.GRADED, 0.0)[apl] == 1.0).all()
    old = sub.select(["APL"])
    assert (split.ptr[old + 1] - split.ptr[old] == 0).all()  # the whole cells send nothing now
    assert (split.in_synapses[apl] > 0).sum() >= apl.size - 2
    kc = split.select(["KCg-m"])[0]
    assert (split.post[split.ptr[kc] : split.ptr[kc + 1]] >= sub.n).any()  # a KC reaches a node


def test_the_preparation_injects_a_holding_current_and_restores_every_table(full) -> None:
    p = lif.Params(gain=lif.NETWORK_GAIN)
    before = lif.operating_point(full, p)
    r = lif.resistance(full)
    kc_reversal = lif.E_I_FAMILY[kenyon.KC_FAMILY]
    assert kc_reversal != lif.E_I, "step 6 refuted the network E_I for a KC at Inada's hold"
    with kenyon.preparation(frame="mixed"):  # the hold alone; the frame's thresholds are below
        rest, v_th, reset, tau = lif.operating_point(full, p)
        assert lif.E_I == -60.0  # the preparation is the KCs' alone: the network constant holds
        assert lif.E_I_FAMILY[kenyon.KC_FAMILY] == kc_reversal
        for idx in kenyon.kcs(full).values():
            assert np.allclose(rest[idx], kenyon.INADA_HOLD_MV)
            # v_th, v_reset, tau_m and R_in belong to the cell: a DC hold moves none of them
            assert np.allclose(v_th[idx], before[1][idx])
            assert np.allclose(reset[idx], before[2][idx])
            assert np.allclose(tau[idx], before[3][idx])
            assert np.allclose(r[idx], lif.resistance(full)[idx])
            # the hold is hyperpolarising, as Inada's methods state, at this many pA
            assert (kenyon.INADA_HOLD_MV - np.median(before[0][idx])) / np.median(r[idx]) < 0
        # The reversal is a KC family row, not the network constant, so no cell outside the
        # Kenyon cells moves at all: the whole-brain gate cannot see this arm.
        held = np.zeros(full.n, bool)
        held[np.concatenate(list(kenyon.kcs(full).values()))] = True
        assert (rest[~held] == before[0][~held]).all()
        # The reversal is the class's, so it reaches the three Kenyon cells whose type is
        # unlabelled and which therefore take no FAMILIES row and no holding current.
        kc = lif.family(full, kenyon.KC_FAMILY)
        assert (kc & ~held).sum() == 3
        e_i = lif.rules(full, p)["e_i"]
        assert (e_i[kc] == kc_reversal).all()
        assert (e_i[~kc] == lif.E_I).all()
    restored = zip(lif.operating_point(full, p), before, strict=True)
    assert all(np.allclose(a, b) for a, b in restored)


def test_the_declared_frame_takes_inada_s_thresholds_and_the_reference_keeps_chen_s(full) -> None:
    p = lif.Params(gain=lif.NETWORK_GAIN)
    before = lif.operating_point(full, p)
    assert kenyon.FRAME == "inada"
    with kenyon.preparation():  # the declared candidate: his hold under his Fig 2C thresholds
        rest, v_th, reset, tau = lif.operating_point(full, p)
        for name, idx in kenyon.kcs(full).items():
            assert np.allclose(rest[idx], kenyon.INADA_HOLD_MV)
            assert np.allclose(v_th[idx], kenyon.INADA_TH[name])
            assert np.allclose(reset[idx], kenyon.INADA_HOLD_MV)  # the frame's rest is its reset
            assert (reset[idx] < v_th[idx]).all()  # Chen's a'/b' reset sat above this threshold
            assert np.allclose(tau[idx], before[3][idx])
    with kenyon.preparation(frame="mixed"):  # the reference arm: the hold alone moves
        _, v_th, reset, _ = lif.operating_point(full, p)
        for idx in kenyon.kcs(full).values():
            assert np.allclose(v_th[idx], before[1][idx])
            assert np.allclose(reset[idx], before[2][idx])
    for arm in ("inada", "mixed"):
        with kenyon.preparation(frame=arm):
            assert lif.operating_point(full, p)[1][kenyon.kcs(full)["g"][0]] == (
                kenyon.INADA_TH["g"] if arm == "inada" else lif._KC["g"][1]  # noqa: SLF001 - the reference row
            )
    restored = zip(lif.operating_point(full, p), before, strict=True)
    assert all(np.allclose(a, b) for a, b in restored)
    assert lif.FAMILIES["type", "KCg-m"] == lif._KC["g"]  # noqa: SLF001 - the table restored to the row


def test_door_s_dl2d_v_label_reaches_both_glomeruli() -> None:
    assert kenyon._split("DL2d/v") == ["DL2d", "DL2v"]  # noqa: SLF001 - the mapping's own split
    assert kenyon._split("DM1") == ["DM1"]  # noqa: SLF001
    hz = kenyon.odour_rates("propionic acid")  # DoOR's ac3A reads 116 Hz under it
    assert hz["DL2d"] == hz["DL2v"] > 100
    assert "DL2d/v" not in hz.index
    assert (kenyon.dose_rates("propionic acid", kenyon.DOSE_PIN)[["DL2d", "DL2v"]] > 100).all()


def test_the_preparation_sweeps_the_kc_reversal_and_restores_the_declared_one(full) -> None:
    p = lif.Params(gain=lif.NETWORK_GAIN)
    declared = lif.E_I_FAMILY[kenyon.KC_FAMILY]
    kc = lif.family(full, kenyon.KC_FAMILY)
    with kenyon.preparation(kenyon.INADA_E_I_MV):
        e_i = lif.rules(full, p)["e_i"]
        assert (e_i[kc] == kenyon.INADA_E_I_MV).all()
        assert (e_i[~kc] == lif.E_I).all()
    assert lif.E_I_FAMILY[kenyon.KC_FAMILY] == declared


def test_door_resolves_turner_s_panel_by_name_or_cas() -> None:
    for name in kenyon.DOOR_CAS:
        hz = kenyon.odour_rates(name)
        assert 40 < len(hz) < 60
        assert hz.max() <= kenyon.DOOR_SCALE[1]
    assert kenyon.odour_rates("OCT").equals(kenyon.odour_rates("3-octanol"))


def test_the_dose_model_pins_door_s_1_100_and_is_not_a_scalar() -> None:
    for name in ("3-octanol", "pentyl acetate", "acetoin"):
        assert np.allclose(kenyon.dose_rates(name, kenyon.DOSE_PIN), kenyon.door_rates(name))
    pin = kenyon.door_rates("pentyl acetate")
    lower = kenyon.dose_rates("pentyl acetate", kenyon.DOSE_PIN - 1)
    assert (lower <= pin + 1e-9).all()
    assert (lower[pin == 0] == 0).all()  # nothing at DoOR's floor rises out of it
    # A decade shifts every pair the same distance in logit10, so a saturated glomerulus keeps
    # far more of its rate than a weak one. One scalar per decade could not do that.
    kept = lower[pin > 0] / pin[pin > 0]
    assert kept.max() > 0.85
    assert kept.min() < 0.35
    assert kept.corr(pin[pin > 0]) > 0.5  # the stronger the pair, the more of its rate it keeps


def test_a_blend_puts_its_shares_on_the_dilution_and_a_map_reaches_each_component() -> None:
    same = kenyon.dose_rates("4O:1M", {"OCT": -2.5, "MCH": -2.5})
    assert np.allclose(same, kenyon.dose_rates("4O:1M", -2.5))
    # 4O:1M is 0.8 of OCT's own dilution with 0.2 of MCH's, so adding MCH's dose to OCT's
    # cannot lower a rate, and raising one component's dilution alone raises the blend
    assert (same >= kenyon.dose_rates("OCT", -2.5 + np.log10(0.8)) - 1e-9).all()
    shifted = kenyon.dose_rates("4O:1M", {"OCT": -2.0, "MCH": -2.5})
    assert (shifted >= same - 1e-9).all()
    assert shifted.max() > same.max()
